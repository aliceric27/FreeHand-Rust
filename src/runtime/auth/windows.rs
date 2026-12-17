//! A protected DACL with one full-access ACE for the process user. Directory ACEs pass to new children.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Component, Path, PathBuf, Prefix};
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::LocalFree;
use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
use windows_sys::Win32::Security::*;
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

fn unsafe_path() -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, "expected a private, user-owned local path without links")
}

/// Never fall back to the working directory or a drive root if the profile cannot be resolved.
pub fn home() -> PathBuf {
    let path = std::env::var_os("FREEHAND_HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::util::home_dir().join(".freehand"));
    // This API cannot return an error. Do not let other callers write sessions into an unprotected home.
    private_dir(&path).expect("cannot secure FREEHAND_HOME; use a dedicated local directory");
    // Old files can have explicit ACEs, independent of the directory's new inheritance policy.
    for name in ["auth.json", "host_id"] {
        secure_existing(&path.join(name)).expect("cannot secure existing Freehand credentials");
    }
    path
}

// Exclude device namespaces, network shares, alternate streams and Win32-normalized aliases before changing ACLs.
fn check_path(path: &Path) -> io::Result<()> {
    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else { return Err(unsafe_path()) };
    if !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
        || parts.next() != Some(Component::RootDir)
        || path.file_name().is_none()
    {
        return Err(unsafe_path());
    }
    for part in parts {
        let Component::Normal(name) = part else { return Err(unsafe_path()) };
        let name = name.to_string_lossy();
        if name.contains(':') || name.ends_with([' ', '.']) {
            return Err(unsafe_path());
        }
    }
    // OPEN_REPARSE_POINT only applies to the last component. Check ancestors from the drive down.
    for part in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        match fs::symlink_metadata(part) {
            Ok(m) if m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 => return Err(unsafe_path()),
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

fn open(path: &Path, access: u32) -> io::Result<File> {
    OpenOptions::new()
        .access_mode(READ_CONTROL | WRITE_DAC | FILE_READ_ATTRIBUTES | access)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

fn private_dir(path: &Path) -> io::Result<()> {
    check_path(path)?;
    fs::create_dir_all(path)?;
    let dir = open(path, 0)?;
    // Compare canonical names so case differences and short names cannot target the profile itself.
    let target = fs::canonicalize(path)?;
    let protected = [std::env::home_dir(), Some(crate::util::home_dir()), Some(std::env::temp_dir())];
    for protected in protected.into_iter().flatten() {
        if fs::canonicalize(protected).is_ok_and(|p| p.starts_with(&target)) {
            return Err(unsafe_path());
        }
    }
    if !target.ends_with(".freehand") && fs::canonicalize(std::env::current_dir()?)? == target {
        return Err(unsafe_path());
    }
    secure(&dir, true)
}

/// Tighten an existing file without following links or changing its parent's ACL.
pub fn private_file(path: &Path) -> std::io::Result<()> {
    check_path(path)?;
    secure(&open(path, 0)?, false)
}

pub(super) fn prepare(path: &Path) -> io::Result<()> {
    private_dir(path.parent().ok_or_else(unsafe_path)?)?;
    secure_existing(path)
}

fn secure_existing(path: &Path) -> io::Result<()> {
    match private_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

pub(super) fn read_private(path: &Path) -> io::Result<String> {
    private_dir(path.parent().ok_or_else(unsafe_path)?)?;
    check_path(path)?;
    let mut file = open(path, FILE_GENERIC_READ)?;
    secure(&file, false)?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

pub(crate) fn write_private(path: &Path, text: &str) -> io::Result<()> {
    prepare(path)?;
    let tmp = path.with_file_name(format!(".{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .access_mode(FILE_GENERIC_WRITE | FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC)
        .share_mode(0)
        .open(&tmp)?;
    let result = (|| {
        secure(&file, false)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn check(ok: i32) -> io::Result<()> {
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn secure(file: &File, directory: bool) -> io::Result<()> {
    let handle = file.as_raw_handle();
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: file owns the handle throughout. All buffers are aligned and live until their last Win32 use.
    unsafe {
        check(GetFileInformationByHandle(handle, &mut info))?;
        if GetFileType(handle) != FILE_TYPE_DISK
            || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
            || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0) != directory
            || (!directory && info.nNumberOfLinks != 1)
        {
            return Err(unsafe_path());
        }
        let mut token = null_mut();
        check(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token))?;
        let token = OwnedHandle::from_raw_handle(token);
        #[repr(C)]
        struct User(TOKEN_USER, [u8; SECURITY_MAX_SID_SIZE as usize]);
        let mut user = std::mem::MaybeUninit::<User>::uninit();
        let mut len = 0;
        check(GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            user.as_mut_ptr().cast(),
            size_of::<User>() as u32,
            &mut len,
        ))?;
        // The returned SID points into user, so do not move the buffer.
        let sid = (*user.as_ptr()).0.User.Sid;
        // Elevated tokens can create objects owned by their default owner group (Administrators).
        // Accept only this token's owner or user, but grant access to the individual user alone.
        let mut owner = std::mem::MaybeUninit::<User>::uninit();
        check(GetTokenInformation(
            token.as_raw_handle(),
            TokenOwner,
            owner.as_mut_ptr().cast(),
            size_of::<User>() as u32,
            &mut len,
        ))?;
        let default_owner = (*owner.as_ptr().cast::<TOKEN_OWNER>()).Owner;
        let flags = if directory { OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE } else { 0 };
        const HEADER: usize = size_of::<ACL>() + std::mem::offset_of!(ACCESS_ALLOWED_ACE, SidStart);
        let mut storage = [0u32; (HEADER + SECURITY_MAX_SID_SIZE as usize).div_ceil(4)];
        let acl = storage.as_mut_ptr().cast::<ACL>();
        let size = HEADER + GetLengthSid(sid) as usize;
        check(InitializeAcl(acl, size as u32, ACL_REVISION))?;
        check(AddAccessAllowedAceEx(acl, ACL_REVISION, flags, FILE_ALL_ACCESS, sid))?;
        let expected = std::slice::from_raw_parts(acl.cast::<u8>(), size);
        if is_private(file, sid, default_owner, expected)? {
            return Ok(());
        }
        // Set only this handle's DACL. SetSecurityInfo would also propagate through an existing directory tree.
        let mut descriptor = SECURITY_DESCRIPTOR {
            Revision: 1,
            Control: SE_DACL_PRESENT | SE_DACL_PROTECTED,
            Dacl: acl,
            ..Default::default()
        };
        let security = DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION;
        check(SetKernelObjectSecurity(handle, security, (&raw mut descriptor).cast()))?;
        // Some filesystems accept ACL updates without persisting them.
        if !is_private(file, sid, default_owner, expected)? {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "private ACL did not persist"));
        }
    }
    Ok(())
}

unsafe fn is_private(file: &File, sid: PSID, default_owner: PSID, expected: &[u8]) -> io::Result<bool> {
    let (mut owner, mut acl, mut sd) = (null_mut(), null_mut(), null_mut());
    // SAFETY: owner and acl are borrowed from sd, a single LocalFree allocation. sid is the live token user SID.
    unsafe {
        let status = GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            &mut acl,
            null_mut(),
            &mut sd,
        );
        if status != 0 {
            return Err(io::Error::from_raw_os_error(status as i32));
        }
        let mut control = 0;
        let mut revision = 0;
        let owned = !owner.is_null() && (EqualSid(owner, sid) != 0 || EqualSid(owner, default_owner) != 0);
        let private = GetSecurityDescriptorControl(sd, &mut control, &mut revision) != 0
            && control & SE_DACL_PROTECTED != 0
            && !acl.is_null()
            && (*acl).AclSize as usize == expected.len()
            && std::slice::from_raw_parts(acl.cast::<u8>(), expected.len()) == expected;
        LocalFree(sd);
        if !owned {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "unexpected file owner"));
        }
        Ok(private)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsafe_home_names() {
        for name in [r".", r"relative", r"C:\", r"C:home", r"C:\foo\..\bar", r"C:\file:stream", r"\\server\share\dir"] {
            assert!(check_path(Path::new(name)).is_err());
        }
    }

    #[test]
    fn protects_existing_files_before_reading() {
        let dir = tempfile::tempdir().unwrap();
        let store = super::super::Store::new(Some(dir.path()));
        fs::write(&store.path, r#"{"active":"existing"}"#).unwrap();
        assert_eq!(store.load()["active"], "existing");
        for path in [dir.path(), store.path.as_path()] {
            let file = open(path, 0).unwrap();
            let mut sd = null_mut();
            let mut acl = null_mut();
            // SAFETY: the returned ACL lives in sd until LocalFree.
            unsafe {
                assert_eq!(
                    GetSecurityInfo(
                        file.as_raw_handle(),
                        SE_FILE_OBJECT,
                        DACL_SECURITY_INFORMATION,
                        null_mut(),
                        null_mut(),
                        &mut acl,
                        null_mut(),
                        &mut sd,
                    ),
                    0
                );
                let mut control = 0;
                let mut revision = 0;
                check(GetSecurityDescriptorControl(sd, &mut control, &mut revision)).unwrap();
                assert_ne!(control & SE_DACL_PROTECTED, 0);
                assert!(!acl.is_null());
                assert_eq!((*acl).AceCount, 1);
                LocalFree(sd);
            }
        }
    }
}
