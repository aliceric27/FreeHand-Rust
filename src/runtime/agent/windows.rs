//! A shell must join its job before it can spawn children, including during shell startup.

use super::{Agent, Waited};
use std::fs::File;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};
use std::ptr;
use std::time::Duration;
use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::{
    GetProcessIdOfThread, OpenThread, ResumeThread, CREATE_NO_WINDOW, CREATE_SUSPENDED,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

fn new_job() -> io::Result<OwnedHandle> {
    // SAFETY: null attributes make this unnamed job non-inheritable. Only this owner can keep it alive.
    let raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the successful call transferred a fresh handle to us.
    let job = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: the information class matches the live buffer and its size.
    let ok = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            ptr::from_ref(&limits).cast(),
            size_of_val(&limits) as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(job)
}

fn assign_and_resume(job: &OwnedHandle, child: &Child) -> io::Result<()> {
    // SAFETY: both handles are live and the process has been created suspended.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // Stable std::process::Child doesn't expose the primary thread handle. Before startup the shell has
    // only its initial thread. Verify ownership again after opening in case a thread ID was recycled.
    // SAFETY: the snapshot and thread handles are checked before adoption; entry has the required size.
    unsafe {
        let raw = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if raw == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let snapshot = OwnedHandle::from_raw_handle(raw);
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut found = Thread32First(snapshot.as_raw_handle(), &mut entry);
        while found != 0 {
            if entry.th32OwnerProcessID == child.id() {
                let access = THREAD_SUSPEND_RESUME | THREAD_QUERY_LIMITED_INFORMATION;
                let raw = OpenThread(access, 0, entry.th32ThreadID);
                if raw.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let thread = OwnedHandle::from_raw_handle(raw);
                if GetProcessIdOfThread(thread.as_raw_handle()) == child.id() {
                    match ResumeThread(thread.as_raw_handle()) {
                        1 => return Ok(()),
                        u32::MAX => return Err(io::Error::last_os_error()),
                        _ => return Err(io::Error::other("unexpected shell thread suspend count")),
                    }
                }
            }
            found = Thread32Next(snapshot.as_raw_handle(), &mut entry);
        }
    }
    Err(io::Error::other("could not find suspended shell thread"))
}

pub(super) fn run(agent: &mut Agent, mut command: Command, mut output: File, timeout: Duration) -> io::Result<Waited> {
    let job = new_job()?;
    let (mut reader, writer) = io::pipe()?;
    command.stdout(writer.try_clone()?).stderr(writer).creation_flags(CREATE_SUSPENDED | CREATE_NO_WINDOW);
    let mut child = command.spawn()?;
    drop(command); // Close both parent writers so EOF is possible.
    if let Err(error) = assign_and_resume(&job, &child) {
        // Assignment itself may have failed, so closing the job alone is not enough.
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    let capture = std::thread::Builder::new().spawn(move || io::copy(&mut reader, &mut output))?;
    // Closing the job kills the tree. Even on normal exit or a wait error, dropping the unused closure
    // closes it before joining the reader: a surviving descendant could otherwise hold the pipe open.
    let waited = agent.wait_command(&mut child, timeout, move || drop(job));
    let copied = capture.join().map_err(|_| io::Error::other("shell output reader panicked"))?;
    if !matches!(waited, Ok(Waited::Cancelled)) {
        copied?;
    }
    waited
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};

    fn cmd(script: &str) -> Command {
        let mut command = Command::new("cmd.exe");
        command.args(["/d", "/s", "/c"]).raw_arg(script);
        command
    }

    #[test]
    fn captures_both_streams_and_exit_code() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = Agent::new(dir.path()).unwrap();
        let path = agent.out_path(0);
        let command = cmd("echo first & echo second 1>&2 & exit /b 7");
        let result = run(&mut agent, command, File::create(&path).unwrap(), Duration::from_secs(10)).unwrap();
        assert!(matches!(result, Waited::Exited(status) if status.code() == Some(7)));
        let text = std::fs::read_to_string(path).unwrap();
        assert_eq!(text.split_whitespace().collect::<Vec<_>>(), ["first", "second"]);
    }

    fn slow_shell(dir: &std::path::Path) -> Command {
        let mut command = cmd(r#"""%TEST_EXE%" --exact --ignored runtime::agent::windows::tests::descendant""#);
        command.env("TEST_EXE", std::env::current_exe().unwrap()).env("FH_TEST_PID_FILE", dir.join("pid"));
        command
    }

    #[test]
    fn timeout_stops_the_shell() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = Agent::new(dir.path()).unwrap();
        let output = File::create(agent.out_path(0)).unwrap();
        let result = run(&mut agent, slow_shell(dir.path()), output, Duration::from_millis(250)).unwrap();
        assert!(matches!(result, Waited::TimedOut(_)));
    }

    #[test]
    fn cancel_kills_shell_and_descendant() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let mut agent = Agent::new(dir.path()).unwrap();
        let shared = agent.shared.clone();
        let output = File::create(agent.out_path(0)).unwrap();
        let command = slow_shell(dir.path());
        let cancel = std::thread::spawn(move || {
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(10) {
                if let Some(pid) = std::fs::read_to_string(&pid_file).ok().and_then(|s| s.parse().ok()) {
                    // SAFETY: hold a synchronization handle across cancellation to avoid testing a reused PID.
                    let raw = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
                    assert!(!raw.is_null());
                    let process = unsafe { OwnedHandle::from_raw_handle(raw) };
                    shared.cancel();
                    return process;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            shared.cancel();
            panic!("descendant did not start");
        });
        let result = run(&mut agent, command, output, Duration::from_secs(15)).unwrap();
        let process = cancel.join().unwrap();
        assert!(matches!(result, Waited::Cancelled));
        // SAFETY: the handle remains live for the entire wait.
        assert_eq!(unsafe { WaitForSingleObject(process.as_raw_handle(), 2000) }, WAIT_OBJECT_0);
    }

    #[test]
    #[ignore = "run only as a child of the test shell"]
    fn descendant() {
        if let Some(path) = std::env::var_os("FH_TEST_PID_FILE") {
            std::fs::write(path, std::process::id().to_string()).unwrap();
            std::thread::sleep(Duration::from_secs(20));
        }
    }
}
