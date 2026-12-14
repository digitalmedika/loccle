//! Shared filesystem policy for the opt-in reading and writing tools. The workspace
//! must be trusted against concurrent external renames (not an OS sandbox).
use crate::ToolError;
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    path::{Component, Path, PathBuf},
    sync::{Mutex, MutexGuard},
};

/// Controls which filesystem locations local file tools (`read_files`, `apply_patch`,
/// `editor`) are permitted to access.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PathScope {
    /// Restrict paths to resolve inside the agent's `cwd` (default).
    #[default]
    WorkspaceOnly,
    /// Allow paths inside `cwd` or inside any of the additional root directories.
    AllowedRoots(Vec<PathBuf>),
    /// Allow any relative or absolute path on the host filesystem.
    Unrestricted,
}

/// Configuration for local filesystem tools (`read_files`, `apply_patch`, `editor`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FsToolOptions {
    /// Path containment policy. Defaults to [`PathScope::WorkspaceOnly`].
    pub scope: PathScope,
    /// Whether write tools (`apply_patch`, `editor`) may follow symbolic links to target files.
    /// Defaults to `false` for [`PathScope::WorkspaceOnly`] and [`PathScope::AllowedRoots`],
    /// and `true` when constructed via [`FsToolOptions::unrestricted()`].
    pub follow_symlinks: bool,
}

impl FsToolOptions {
    /// Restrict file access strictly to `cwd` and refuse symlinks on write (default).
    pub fn workspace_only() -> Self {
        Self::default()
    }

    /// Allow file access inside `cwd` plus the specified additional root directories.
    pub fn allowed_roots<I, P>(roots: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        Self {
            scope: PathScope::AllowedRoots(roots.into_iter().map(Into::into).collect()),
            follow_symlinks: false,
        }
    }

    /// Allow reading and editing files anywhere on the host filesystem, including outside `cwd`.
    pub fn unrestricted() -> Self {
        Self {
            scope: PathScope::Unrestricted,
            follow_symlinks: true,
        }
    }

    /// Override whether write tools follow symbolic links.
    pub fn with_follow_symlinks(mut self, follow: bool) -> Self {
        self.follow_symlinks = follow;
        self
    }

    /// Check whether a canonicalized existing path is permitted for read operations.
    pub(super) fn allows_canonical_read(&self, cwd_root: &Path, canonical_path: &Path) -> bool {
        match &self.scope {
            PathScope::WorkspaceOnly => canonical_path.starts_with(cwd_root),
            PathScope::AllowedRoots(extra) => {
                if canonical_path.starts_with(cwd_root) {
                    return true;
                }
                extra.iter().any(|root| {
                    fs::canonicalize(root)
                        .or_else(|_| std::path::absolute(root).map(|p| normalize_lexical(&p)))
                        .is_ok_and(|resolved| canonical_path.starts_with(&resolved))
                })
            }
            PathScope::Unrestricted => true,
        }
    }
}

const MAX_BYTES: u64 = 16 * 1024 * 1024;
static EDITS: Mutex<()> = Mutex::new(());
pub(super) fn lock() -> Result<MutexGuard<'static, ()>, ToolError> {
    EDITS
        .lock()
        .map_err(|_| ToolError::new("Workspace edit lock poisoned"))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                }
            }
            Component::Normal(name) => out.push(name),
        }
    }
    out
}

/// Reject symlink components, including dangling links at not-yet-created
/// destinations. Return an absolute, normalized path below the workspace root.
#[cfg(test)]
pub(super) fn resolve(cwd: &Path, input: &str) -> Result<PathBuf, ToolError> {
    resolve_with_options(cwd, input, &FsToolOptions::workspace_only())
}

/// Resolve an edit target path according to [`FsToolOptions`].
pub(super) fn resolve_with_options(
    cwd: &Path,
    input: &str,
    options: &FsToolOptions,
) -> Result<PathBuf, ToolError> {
    if input.trim().is_empty() {
        return Err("Expected a workspace file path".into());
    }
    match &options.scope {
        PathScope::WorkspaceOnly => resolve_under_workspace(cwd, input, options.follow_symlinks),
        PathScope::AllowedRoots(extra_roots) => {
            resolve_under_allowed_roots(cwd, input, extra_roots, options.follow_symlinks)
        }
        PathScope::Unrestricted => resolve_unrestricted(cwd, input, options.follow_symlinks),
    }
}

fn resolve_under_workspace(
    cwd: &Path,
    input: &str,
    follow_symlinks: bool,
) -> Result<PathBuf, ToolError> {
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
    walk_under_root(&root, relative, follow_symlinks, "Path must stay within cwd")
}

fn resolve_under_allowed_roots(
    cwd: &Path,
    input: &str,
    extra_roots: &[PathBuf],
    follow_symlinks: bool,
) -> Result<PathBuf, ToolError> {
    if extra_roots.is_empty() {
        return resolve_under_workspace(cwd, input, follow_symlinks);
    }
    let primary_root = fs::canonicalize(cwd)?;
    let original_primary = normalize_lexical(&std::path::absolute(cwd)?);
    let raw = Path::new(input);
    let candidate = if raw.is_absolute() {
        normalize_lexical(raw)
    } else {
        normalize_lexical(&primary_root.join(raw))
    };

    let mut roots = vec![(primary_root, original_primary)];
    for extra in extra_roots {
        let orig = normalize_lexical(&std::path::absolute(extra)?);
        let canon = fs::canonicalize(extra).unwrap_or_else(|_| orig.clone());
        roots.push((canon, orig));
    }

    for (canon_root, orig_root) in &roots {
        if let Ok(rel) = candidate
            .strip_prefix(canon_root)
            .or_else(|_| candidate.strip_prefix(orig_root))
        {
            return walk_under_root(
                canon_root,
                rel,
                follow_symlinks,
                "Path must stay within allowed roots",
            );
        }
    }
    Err("Path must stay within allowed roots".into())
}

fn walk_under_root(
    root: &Path,
    relative: &Path,
    follow_symlinks: bool,
    escape_error: &str,
) -> Result<PathBuf, ToolError> {
    let mut path = root.to_path_buf();
    for component in relative.components() {
        match component {
            Component::Normal(name) => {
                path.push(name);
                if !follow_symlinks {
                    match fs::symlink_metadata(&path) {
                        Ok(m) if m.is_symlink() => {
                            return Err("Refusing to edit through a symbolic link".into());
                        }
                        Ok(_) => (),
                        Err(e) if e.kind() == ErrorKind::NotFound => (),
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            Component::CurDir => (),
            Component::ParentDir if path != root => {
                path.pop();
            }
            _ => return Err(ToolError::new(escape_error)),
        }
    }
    if path == root {
        return Err("Expected a file, not the workspace root".into());
    }
    if follow_symlinks {
        let resolved = canonicalize_allowing_missing(&path)?;
        if !resolved.starts_with(root) {
            return Err(ToolError::new(escape_error));
        }
        return validate_final_target(&resolved, true);
    }
    validate_final_target(&path, false)
}

fn resolve_unrestricted(
    cwd: &Path,
    input: &str,
    follow_symlinks: bool,
) -> Result<PathBuf, ToolError> {
    let root = fs::canonicalize(cwd)?;
    let raw = Path::new(input);
    let candidate = if raw.is_absolute() {
        normalize_lexical(raw)
    } else {
        normalize_lexical(&root.join(raw))
    };
    if candidate.parent().is_none() {
        return Err("Expected a file path".into());
    }
    if follow_symlinks {
        let resolved = canonicalize_allowing_missing(&candidate)?;
        validate_final_target(&resolved, true)
    } else {
        match fs::symlink_metadata(&candidate) {
            Ok(m) if m.is_symlink() => {
                return Err("Refusing to edit through a symbolic link".into());
            }
            Ok(m) if !m.is_file() => return Err("Expected a regular file".into()),
            Ok(_) => Ok(candidate),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let resolved = canonicalize_allowing_missing(&candidate)?;
                Ok(resolved)
            }
            Err(e) => Err(e.into()),
        }
    }
}

fn canonicalize_allowing_missing(path: &Path) -> Result<PathBuf, ToolError> {
    let mut missing = Vec::new();
    let mut cur = path;
    loop {
        match fs::symlink_metadata(cur) {
            Ok(meta) => {
                if meta.is_symlink() && fs::metadata(cur).is_err() {
                    return Err("Refusing to edit through a dangling symbolic link".into());
                }
                let mut resolved = fs::canonicalize(cur)?;
                if !missing.is_empty() && !resolved.is_dir() {
                    return Err("Expected a directory ancestor".into());
                }
                for name in missing.into_iter().rev() {
                    resolved.push(name);
                }
                return Ok(resolved);
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let Some(name) = cur.file_name() else {
                    return Ok(path.to_path_buf());
                };
                missing.push(name.to_os_string());
                let Some(parent) = cur.parent() else {
                    return Ok(path.to_path_buf());
                };
                cur = parent;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn validate_final_target(path: &Path, follow_symlinks: bool) -> Result<PathBuf, ToolError> {
    if path.parent().is_none() {
        return Err("Expected a file path".into());
    }
    let meta_res = if follow_symlinks {
        fs::metadata(path)
    } else {
        fs::symlink_metadata(path)
    };
    match meta_res {
        Ok(m) if !m.is_file() => Err("Expected a regular file".into()),
        Ok(_) => Ok(path.to_path_buf()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(path.to_path_buf()),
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

    #[test]
    fn unrestricted_and_allowed_roots_resolve_outside_cwd() {
        let parent = tempfile::tempdir().unwrap();
        let cwd = parent.path().join("workspace");
        let sibling = parent.path().join("sibling");
        let other = parent.path().join("other");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&other).unwrap();

        let sibling_file = sibling.join("doc.md");
        fs::write(&sibling_file, "hi\n").unwrap();

        // AllowedRoots permits cwd + sibling, rejects other.
        let allowed = FsToolOptions::allowed_roots([&sibling]);
        let rel = resolve_with_options(&cwd, "../sibling/doc.md", &allowed).unwrap();
        assert_eq!(rel, fs::canonicalize(&sibling_file).unwrap());
        let abs = resolve_with_options(&cwd, sibling_file.to_str().unwrap(), &allowed).unwrap();
        assert_eq!(abs, fs::canonicalize(&sibling_file).unwrap());
        assert!(resolve_with_options(&cwd, "../other/nope.txt", &allowed).is_err());

        // Unrestricted permits relative escapes, absolute paths, and creating new files outside cwd.
        let unrestricted = FsToolOptions::unrestricted();
        let new_file = resolve_with_options(&cwd, "../other/sub/created.txt", &unrestricted).unwrap();
        write_text(&new_file, "created\n").unwrap();
        assert_eq!(read_text(&new_file).unwrap(), "created\n");
        let abs_other =
            resolve_with_options(&cwd, other.join("sub/created.txt").to_str().unwrap(), &unrestricted)
                .unwrap();
        assert_eq!(abs_other, fs::canonicalize(&new_file).unwrap());

        // Still rejects directories and filesystem root.
        assert!(resolve_with_options(&cwd, "../other", &unrestricted).is_err());
        assert!(resolve_with_options(&cwd, "/", &unrestricted).is_err());
    }
}
