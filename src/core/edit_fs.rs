//! Shared filesystem policy for the two opt-in writing tools. The workspace
//! must be trusted against concurrent external renames (not an OS sandbox).
use crate::ToolError;
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    path::{Component, Path, PathBuf},
    sync::{Mutex, MutexGuard},
};

const MAX_BYTES: u64 = 16 * 1024 * 1024;
static EDITS: Mutex<()> = Mutex::new(());
pub(super) fn lock() -> Result<MutexGuard<'static, ()>, ToolError> {
    EDITS
        .lock()
        .map_err(|_| ToolError::new("Workspace edit lock poisoned"))
}

/// Reject symlink components, including dangling links at not-yet-created
/// destinations. Return an absolute, normalized path below the workspace root.
pub(super) fn resolve(cwd: &Path, input: &str) -> Result<PathBuf, ToolError> {
    if input.trim().is_empty() {
        return Err("Expected a workspace file path".into());
    }
    let root = fs::canonicalize(cwd)?;
    let raw = Path::new(input);
    let original_root = std::path::absolute(cwd)?;
    let relative = if raw.is_absolute() {
        raw.strip_prefix(&root)
            .or_else(|_| raw.strip_prefix(&original_root))
            .map_err(|_: std::path::StripPrefixError| ToolError::new("Path must stay within cwd"))?
    } else {
        raw
    };
    let mut path = root.clone();
    for component in relative.components() {
        match component {
            Component::Normal(name) => {
                path.push(name);
                match fs::symlink_metadata(&path) {
                    Ok(m) if m.is_symlink() => {
                        return Err("Refusing to edit through a symbolic link".into());
                    }
                    Ok(_) => (),
                    Err(e) if e.kind() == ErrorKind::NotFound => (),
                    Err(e) => return Err(e.into()),
                }
            }
            Component::CurDir => (),
            Component::ParentDir if path != root => {
                path.pop();
            }
            _ => return Err("Path must stay within cwd".into()),
        }
    }
    if path == root {
        return Err("Expected a file, not the workspace root".into());
    }
    match fs::symlink_metadata(&path) {
        Ok(m) if !m.is_file() => Err("Expected a regular file".into()),
        Ok(_) => Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e.into()),
    }
}

pub(super) fn read_text(path: &Path) -> Result<String, ToolError> {
    let mut text = String::new();
    fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_string(&mut text)?;
    check_text(&text)?;
    Ok(text)
}
pub(super) fn check_text(text: &str) -> Result<(), ToolError> {
    if text.len() as u64 > MAX_BYTES || text.contains('\0') {
        Err("Edit requires a UTF-8 text file of at most 16 MiB without NUL bytes".into())
    } else {
        Ok(())
    }
}
/// Stage beside the destination so a failed write cannot truncate an existing file.
pub(super) fn write_text(path: &Path, text: &str) -> Result<(), ToolError> {
    check_text(text)?;
    let parent = path.parent().ok_or("Expected a file path")?;
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(text.as_bytes())?;
    match fs::metadata(path) {
        Ok(m) => {
            if m.permissions().readonly() {
                return Err("Target file is read-only".into());
            }
            tmp.as_file().set_permissions(m.permissions())?;
        }
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_tools_share_scope_and_text_checks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let file = resolve(root, "new/note.txt").unwrap();
        write_text(&file, "original\n").unwrap();
        assert_eq!(
            file,
            resolve(root, root.join("new/note.txt").to_str().unwrap()).unwrap()
        );
        assert!(resolve(root, "../outside.txt").is_err());
        assert!(resolve(root, ".").is_err());
        assert!(resolve(root, "new").is_err());
        assert!(write_text(&file, "\0").is_err());
        assert_eq!(read_text(&file).unwrap(), "original\n");
    }
    #[cfg(unix)]
    #[test]
    fn refuses_symlink_parent_and_dangling_destination() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), root.path().join("link")).unwrap();
        symlink(outside.path().join("missing"), root.path().join("dangling")).unwrap();
        assert!(resolve(root.path(), "link/new.txt").is_err());
        assert!(resolve(root.path(), "dangling").is_err());
    }
}
