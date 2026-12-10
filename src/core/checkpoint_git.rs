//! Git plumbing for turn checkpoints.
//!
//! Modeled on Cline's `hooks/checkpoint-hooks.ts` (snapshot creation, private
//! refs) and `session/checkpoint-restore.ts` (`applyCheckpointToWorktree`).
//! Snapshots are stash-shaped commits so `git stash apply` can restore them:
//! `^1` is the base commit, `^2` the index commit, and an optional `^3` the
//! untracked-files commit. They are kept reachable through
//! `refs/sontoloyo/checkpoints/{session}/{run}` so the user's own
//! `git stash list` stays clean.
use super::checkpoint::CheckpointKind;
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Cline's `refs/cline/checkpoints` namespace, renamed for this SDK.
pub const CHECKPOINT_REF_PREFIX: &str = "refs/sontoloyo/checkpoints";

/// Cline pins these for every command that touches the scratch index:
/// `core.ignorestat=true` would mark added entries assume-unchanged (so a
/// modified file keeps its first-turn content in later snapshots), and
/// `core.splitIndex=true` would scatter our private index into the user's
/// `.git`.
const SCRATCH_INDEX_CONFIG: [&str; 4] =
    ["-c", "core.ignorestat=false", "-c", "core.splitIndex=false"];

/// Message of the commit that records untracked files as third parent.
const UNTRACKED_COMMIT_MESSAGE: &str = "untracked files on sontoloyo checkpoint";

/// Message of the synthesized index parent commit (clean-worktree snapshot).
const INDEX_COMMIT_MESSAGE: &str = "index on sontoloyo checkpoint";

/// Result of one `git` invocation.
struct GitOutput {
    success: bool,
    stdout: Vec<u8>,
    stderr: String,
}

impl GitOutput {
    /// Trimmed stdout as lossy UTF-8.
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.stdout).trim().to_string()
    }
}

/// Run `git -C <cwd> <args>` with no stdin and captured output.
fn run_git(cwd: &Path, args: &[&str]) -> io::Result<GitOutput> {
    let output = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .stdin(Stdio::null())
        .output()?;
    Ok(GitOutput {
        success: output.status.success(),
        stdout: output.stdout,
        stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
    })
}

/// Like [`run_git`], but with a private `GIT_INDEX_FILE`.
fn run_git_with_index(cwd: &Path, index_file: &Path, args: &[&str]) -> io::Result<GitOutput> {
    let output = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(SCRATCH_INDEX_CONFIG)
        .args(args)
        .env("GIT_INDEX_FILE", index_file)
        .stdin(Stdio::null())
        .output()?;
    Ok(GitOutput {
        success: output.status.success(),
        stdout: output.stdout,
        stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
    })
}

/// Like [`run_git_with_index`], but feeds a NUL-delimited list on stdin.
fn run_git_with_index_stdin(
    cwd: &Path,
    index_file: &Path,
    args: &[&str],
    input: &[u8],
) -> io::Result<GitOutput> {
    let mut child = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(SCRATCH_INDEX_CONFIG)
        .args(args)
        .env("GIT_INDEX_FILE", index_file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // A child that exits before consuming stdin closes the pipe; the exit
    // status is the real signal, so the write error is ignored on purpose.
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input);
    }
    let output = child.wait_with_output()?;
    Ok(GitOutput {
        success: output.status.success(),
        stdout: output.stdout,
        stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
    })
}

/// Failure of a git command, carrying the command line and its stderr.
fn git_error(args: &[&str], stderr: &str) -> io::Error {
    io::Error::other(format!("git {} failed: {stderr}", args.join(" ")))
}

/// Run a git command and return its trimmed stdout, failing on a non-zero exit.
fn run_git_checked(cwd: &Path, args: &[&str]) -> io::Result<String> {
    let output = run_git(cwd, args)?;
    if !output.success {
        return Err(git_error(args, &output.stderr));
    }
    Ok(output.text())
}

/// Resolve a revision to a commit id; `None` when it does not exist.
fn resolve_commit(cwd: &Path, rev: &str) -> io::Result<Option<String>> {
    let output = run_git(cwd, &["rev-parse", "--verify", rev])?;
    if !output.success {
        return Ok(None);
    }
    let sha = output.text();
    Ok(if sha.is_empty() { None } else { Some(sha) })
}

/// Commits reachable from `to` but not from `from`; `0` when unknown.
fn count_commits_between(cwd: &Path, from: &str, to: &str) -> usize {
    let range = format!("{from}..{to}");
    match run_git(cwd, &["rev-list", "--count", &range]) {
        Ok(output) if output.success => output.text().parse().unwrap_or(0),
        _ => 0,
    }
}

/// Reject a session id that would escape or inject into the ref path.
fn validate_session_id(session_id: &str) -> io::Result<()> {
    let valid = !session_id.is_empty()
        && session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if valid {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid session id for a checkpoint ref: {session_id:?}"),
        ))
    }
}

/// Cline's `checkpointScratchDir`: per-session scratch space for the temporary
/// index used to snapshot untracked files. Never inside the worktree.
pub fn scratch_dir(cwd: &Path, session_id: &str) -> PathBuf {
    // Hashing avoids sanitization collisions between distinct ids, and folding
    // in `cwd` keeps a session restored against a different workspace from
    // inheriting a foreign index.
    let mut hasher = DefaultHasher::new();
    cwd.hash(&mut hasher);
    session_id.hash(&mut hasher);
    std::env::temp_dir()
        .join("sontoloyo-checkpoints")
        .join(format!("{:016x}", hasher.finish()))
}

/// Cline probes this once per turn and re-checks after a miss, because a
/// workspace can become a repository mid-session.
pub fn is_git_repository(cwd: &Path) -> bool {
    match run_git(cwd, &["rev-parse", "--is-inside-work-tree"]) {
        Ok(output) => output.success && output.text() == "true",
        Err(_) => false,
    }
}

/// `git rev-parse HEAD`, or `None` before the first commit.
pub fn head_commit(cwd: &Path) -> io::Result<Option<String>> {
    resolve_commit(cwd, "HEAD")
}

/// Builds a commit whose tree holds only the current untracked (and not
/// git-ignored) files, without touching the worktree or the real index. This
/// mirrors the third parent `git stash create --include-untracked` records,
/// which the plain `git stash create` used here omits.
fn create_untracked_parent_commit(cwd: &Path, scratch_dir: &Path) -> io::Result<Option<String>> {
    let listing = run_git_checked(cwd, &["ls-files", "--others", "--exclude-standard", "-z"])?;
    let untracked: Vec<String> = listing
        .split('\0')
        .filter(|entry| !entry.is_empty())
        .map(str::to_string)
        .collect();
    if untracked.is_empty() {
        return Ok(None);
    }
    // The index and pathspec enumerate workspace paths, so keep the directory
    // private on unix (a no-op elsewhere).
    std::fs::create_dir_all(scratch_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(scratch_dir, std::fs::Permissions::from_mode(0o700));
    }
    let index_file = scratch_dir.join("index");
    let pathspec_file = scratch_dir.join("pathspec");
    // Paths go through a NUL-delimited pathspec file so a large untracked set
    // cannot overflow the command-line argument limit.
    let mut pathspec = untracked.join("\0");
    pathspec.push('\0');
    std::fs::write(&pathspec_file, pathspec)?;
    let pathspec_arg = pathspec_file
        .to_str()
        .ok_or_else(|| io::Error::other("checkpoint scratch path is not valid UTF-8"))?;
    let add_args = [
        "add",
        "--force",
        "--pathspec-from-file",
        pathspec_arg,
        "--pathspec-file-nul",
    ];
    let first_attempt = run_git_with_index(cwd, &index_file, &add_args)?;
    if !first_attempt.success {
        // A listed file vanishing before the add is a per-turn race, not index
        // damage, so it must not reset the cache. A corrupt index or a stale
        // index.lock would otherwise fail every turn from here on: clear both
        // and rebuild once.
        if first_attempt.stderr.contains("did not match any files") {
            return Err(git_error(&add_args, &first_attempt.stderr));
        }
        let _ = std::fs::remove_file(&index_file);
        let mut lock_path = index_file.clone().into_os_string();
        lock_path.push(".lock");
        let _ = std::fs::remove_file(PathBuf::from(lock_path));
        let retry = run_git_with_index(cwd, &index_file, &add_args)?;
        if !retry.success {
            return Err(git_error(&add_args, &retry.stderr));
        }
    }
    // Drop index entries that fell out of the untracked set (file deleted or
    // became tracked) so they cannot ghost into the snapshot tree: `git add`
    // with a pathspec never removes entries. Trailing slashes are normalized
    // because `ls-files --others` reports an untracked nested repository as
    // "sub/" while the index records its gitlink as "sub".
    let indexed = run_git_with_index(cwd, &index_file, &["ls-files", "-z"])?;
    if !indexed.success {
        return Err(git_error(&["ls-files", "-z"], &indexed.stderr));
    }
    let untracked_set: Vec<&str> = untracked
        .iter()
        .map(|path| path.strip_suffix('/').unwrap_or(path.as_str()))
        .collect();
    let indexed_listing = String::from_utf8_lossy(&indexed.stdout).to_string();
    let stale: Vec<&str> = indexed_listing
        .split('\0')
        .filter(|entry| !entry.is_empty())
        .filter(|entry| !untracked_set.contains(entry))
        .collect();
    if !stale.is_empty() {
        let mut input = stale.join("\0");
        input.push('\0');
        // One git process for however many entries went stale, via stdin.
        let removal = run_git_with_index_stdin(
            cwd,
            &index_file,
            &["update-index", "-z", "--force-remove", "--stdin"],
            input.as_bytes(),
        )?;
        if !removal.success {
            return Err(git_error(
                &["update-index", "-z", "--force-remove", "--stdin"],
                &removal.stderr,
            ));
        }
    }
    let tree_output = run_git_with_index(cwd, &index_file, &["write-tree"])?;
    if !tree_output.success {
        return Err(git_error(&["write-tree"], &tree_output.stderr));
    }
    let tree = tree_output.text();
    if tree.is_empty() {
        return Ok(None);
    }
    let commit_output = run_git_with_index(
        cwd,
        &index_file,
        &["commit-tree", &tree, "-m", UNTRACKED_COMMIT_MESSAGE],
    )?;
    if !commit_output.success {
        return Err(git_error(
            &["commit-tree", &tree, "-m", UNTRACKED_COMMIT_MESSAGE],
            &commit_output.stderr,
        ));
    }
    let commit = commit_output.text();
    Ok(if commit.is_empty() {
        None
    } else {
        Some(commit)
    })
}

/// Cline's `createWorktreeStashCommit`: worktree + index + untracked files as a
/// stash-shaped commit. `None` means there was nothing to snapshot (clean
/// worktree without untracked files), so the caller falls back to HEAD.
pub fn create_worktree_stash_commit(
    cwd: &Path,
    scratch_dir: &Path,
    message: &str,
) -> io::Result<Option<String>> {
    // Outside a repository there is nothing to snapshot; the caller would fall
    // back to HEAD, which does not exist either.
    if !is_git_repository(cwd) {
        return Ok(None);
    }
    let stash_output = run_git(cwd, &["stash", "create", message])?;
    let stash_ref = if stash_output.success {
        let sha = stash_output.text();
        if sha.is_empty() { None } else { Some(sha) }
    } else {
        // A repository without any commit cannot create a stash; that is
        // "nothing to snapshot", not a failure.
        None
    };
    let untracked_parent = create_untracked_parent_commit(cwd, scratch_dir)?;

    if let Some(stash_ref) = stash_ref {
        let Some(untracked_parent) = untracked_parent else {
            // Tracked changes only — the plain stash already captures them.
            return Ok(Some(stash_ref));
        };
        let tree = resolve_commit(cwd, &format!("{stash_ref}^{{tree}}"))?;
        let base = resolve_commit(cwd, &format!("{stash_ref}^1"))?;
        let index_parent = resolve_commit(cwd, &format!("{stash_ref}^2"))?;
        let (Some(tree), Some(base), Some(index_parent)) = (tree, base, index_parent) else {
            // Not stash-shaped after all — the plain sha still restores.
            return Ok(Some(stash_ref));
        };
        let commit = run_git(
            cwd,
            &[
                "commit-tree",
                &tree,
                "-p",
                &base,
                "-p",
                &index_parent,
                "-p",
                &untracked_parent,
                "-m",
                message,
            ],
        )?;
        let commit_sha = commit.text();
        if !commit.success || commit_sha.is_empty() {
            return Ok(Some(stash_ref));
        }
        return Ok(Some(commit_sha));
    }

    // The tracked worktree is clean: only synthesize a stash when there are
    // untracked files to preserve, otherwise the caller uses a HEAD checkpoint.
    let Some(untracked_parent) = untracked_parent else {
        return Ok(None);
    };
    let (Some(head), Some(head_tree)) = (
        resolve_commit(cwd, "HEAD")?,
        resolve_commit(cwd, "HEAD^{tree}")?,
    ) else {
        return Ok(None);
    };
    // The index parent mirrors the (unchanged) HEAD tree so the synthesized
    // commit has the parent shape `git stash apply` expects.
    let index_output = run_git(
        cwd,
        &[
            "commit-tree",
            &head_tree,
            "-p",
            &head,
            "-m",
            INDEX_COMMIT_MESSAGE,
        ],
    )?;
    let index_parent = index_output.text();
    if !index_output.success || index_parent.is_empty() {
        return Ok(None);
    }
    let snapshot = run_git(
        cwd,
        &[
            "commit-tree",
            &head_tree,
            "-p",
            &head,
            "-p",
            &index_parent,
            "-p",
            &untracked_parent,
            "-m",
            message,
        ],
    )?;
    let snapshot_sha = snapshot.text();
    if !snapshot.success || snapshot_sha.is_empty() {
        return Ok(None);
    }
    Ok(Some(snapshot_sha))
}

/// `git update-ref refs/sontoloyo/checkpoints/{session}/{run} <commit>`.
pub fn store_checkpoint_ref(
    cwd: &Path,
    session_id: &str,
    run_count: usize,
    commit: &str,
) -> io::Result<()> {
    validate_session_id(session_id)?;
    if commit.is_empty() || commit.starts_with('-') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid checkpoint commit id: {commit:?}"),
        ));
    }
    let ref_name = format!("{CHECKPOINT_REF_PREFIX}/{session_id}/{run_count}");
    run_git_checked(cwd, &["update-ref", &ref_name, commit])?;
    Ok(())
}

/// List the checkpoint refs of one session; `None` when git fails (e.g. not a
/// repository), so deletes stay best-effort.
fn checkpoint_refs(cwd: &Path, session_id: &str) -> io::Result<Option<Vec<String>>> {
    let prefix = format!("{CHECKPOINT_REF_PREFIX}/{session_id}/");
    let output = run_git(cwd, &["for-each-ref", "--format=%(refname)", &prefix])?;
    if !output.success {
        return Ok(None);
    }
    Ok(Some(
        output
            .text()
            .split('\n')
            .map(str::trim)
            .filter(|refname| !refname.is_empty())
            .map(str::to_string)
            .collect(),
    ))
}

/// Trailing path segment of a checkpoint ref, as its run count.
fn ref_run_count(refname: &str) -> Option<usize> {
    refname.rsplit('/').next().and_then(|run| run.parse().ok())
}

/// Delete one ref, ignoring failures: it may already be gone.
fn delete_ref(cwd: &Path, refname: &str) {
    let _ = run_git(cwd, &["update-ref", "-d", refname]);
}

/// Delete every checkpoint ref of one session. Missing refs are not an error.
pub fn delete_checkpoint_refs(cwd: &Path, session_id: &str) -> io::Result<()> {
    validate_session_id(session_id)?;
    let Some(refs) = checkpoint_refs(cwd, session_id)? else {
        return Ok(());
    };
    for refname in refs {
        delete_ref(cwd, &refname);
    }
    Ok(())
}

/// Cline's `retainCheckpointRefs`: drop refs whose run is no longer in history.
pub fn retain_checkpoint_refs(
    cwd: &Path,
    session_id: &str,
    keep_run_counts: &[usize],
) -> io::Result<()> {
    validate_session_id(session_id)?;
    let Some(refs) = checkpoint_refs(cwd, session_id)? else {
        return Ok(());
    };
    for refname in refs {
        let keep = ref_run_count(&refname).is_some_and(|run| keep_run_counts.contains(&run));
        if !keep {
            delete_ref(cwd, &refname);
        }
    }
    Ok(())
}

/// Whether a checkpoint commit still exists and carries an untracked parent.
pub fn checkpoint_captured_untracked(cwd: &Path, checkpoint_ref: &str) -> io::Result<bool> {
    let rev = format!("{checkpoint_ref}^3^{{commit}}");
    let output = run_git(cwd, &["cat-file", "-e", &rev])?;
    Ok(output.success)
}

/// Cline's `applyCheckpointToWorktree`: restore the worktree to a checkpoint
/// after verifying that HEAD is still the commit the checkpoint was made on.
/// A moved HEAD is refused so history is never silently dropped.
pub fn apply_checkpoint_to_worktree(
    cwd: &Path,
    git_ref: &str,
    kind: CheckpointKind,
) -> io::Result<()> {
    if !is_git_repository(cwd) {
        return Err(io::Error::other(format!(
            "{} is not a git repository",
            cwd.display()
        )));
    }
    run_git_checked(cwd, &["cat-file", "-e", &format!("{git_ref}^{{commit}}")])?;
    let restore_base = match kind {
        CheckpointKind::Commit => git_ref.to_string(),
        CheckpointKind::Stash => format!("{git_ref}^1"),
    };
    let restore_base_sha = run_git_checked(
        cwd,
        &[
            "rev-parse",
            "--verify",
            &format!("{restore_base}^{{commit}}"),
        ],
    )?;
    // `git reset --hard` moves the current branch pointer, so if HEAD is no
    // longer the commit this checkpoint was created on (commits were made
    // after it, or the branch was rebased or switched) resetting would
    // silently knock those commits off the branch. Refuse instead of
    // destroying history: the caller can still restore the chat only.
    let current_head = run_git_checked(cwd, &["rev-parse", "--verify", "HEAD"])?;
    if current_head != restore_base_sha {
        let commits_after = count_commits_between(cwd, &restore_base_sha, &current_head);
        let reason = if commits_after > 0 {
            let noun = if commits_after == 1 {
                "commit"
            } else {
                "commits"
            };
            let verb = if commits_after == 1 { "was" } else { "were" };
            format!(
                "{commits_after} {noun} {verb} added to the current branch after this checkpoint and would be removed by the restore"
            )
        } else {
            "the current branch is no longer on the commit this checkpoint was created from (e.g. after a rebase or branch switch)"
                .to_string()
        };
        let short = restore_base_sha.get(..12).unwrap_or(&restore_base_sha);
        return Err(io::Error::other(format!(
            "Cannot restore the workspace: {reason}. Restore the chat only, or move the branch back to {short} manually (e.g. with git reset) before restoring the workspace."
        )));
    }
    if kind == CheckpointKind::Stash {
        run_git_checked(cwd, &["cat-file", "-e", &format!("{git_ref}^2^{{commit}}")])?;
    }
    let captured_untracked = checkpoint_captured_untracked(cwd, git_ref)?;
    // Only clear untracked files for snapshots that captured them (third
    // parent): the `git stash apply` below restores each one to its
    // checkpoint-time content from `^3`, and files created after the
    // checkpoint are meant to be rewound away. `git clean -fd` leaves ignored
    // paths alone, and clearing before the apply also avoids "already exists"
    // conflicts. Two-parent stashes and HEAD fallbacks cannot reconstruct
    // untracked files, so they are left untouched — deleting them would be
    // unrecoverable data loss.
    if captured_untracked {
        run_git_checked(cwd, &["clean", "-fd"])?;
    }
    // `git update-ref <ref> <new> <old>` is git's native compare-and-swap: it
    // moves HEAD to the restore base only if HEAD still points at the commit
    // verified above, closing the race between the guard check and the reset.
    // The bare `reset --hard` then syncs the index and worktree to the
    // already-moved HEAD without touching the branch pointer again.
    run_git_checked(
        cwd,
        &[
            "update-ref",
            "-m",
            "sontoloyo: checkpoint restore",
            "HEAD",
            &restore_base_sha,
            &current_head,
        ],
    )?;
    run_git_checked(cwd, &["reset", "--hard"])?;
    if kind == CheckpointKind::Commit {
        return Ok(());
    }
    run_git_checked(cwd, &["stash", "apply", git_ref])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, process::Command};
    use tempfile::TempDir;

    /// Real git is required; skip gracefully when it is not installed.
    fn git_available() -> bool {
        Command::new("git")
            .arg("--version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }

    /// Run git in `cwd` and return trimmed stdout, panicking on failure.
    fn git_run(cwd: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(args)
            .output()
            .expect("git should be spawnable");
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    }

    /// A repository with one committed file, or `None` when git is missing.
    fn fixture() -> Option<TempDir> {
        if !git_available() {
            return None;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let cwd = dir.path();
        git_run(cwd, &["init", "--quiet"]);
        // commit-tree (used by the snapshot path) needs a committer identity.
        git_run(cwd, &["config", "user.email", "checkpoint@example.com"]);
        git_run(cwd, &["config", "user.name", "Checkpoint Test"]);
        git_run(cwd, &["config", "commit.gpgsign", "false"]);
        fs::write(cwd.join("tracked.txt"), "one\n").expect("write tracked file");
        git_run(cwd, &["add", "tracked.txt"]);
        git_run(cwd, &["commit", "--quiet", "-m", "initial"]);
        Some(dir)
    }

    #[test]
    fn scratch_dir_is_stable_and_outside_the_worktree() {
        let cwd = Path::new("/tmp/some-workspace");
        let first = scratch_dir(cwd, "session-a");
        let second = scratch_dir(cwd, "session-a");
        assert_eq!(first, second, "repeated calls must return the same path");
        assert_ne!(first, scratch_dir(cwd, "session-b"));
        assert_ne!(first, scratch_dir(Path::new("/tmp/other"), "session-a"));
        assert!(
            !first.starts_with(cwd),
            "scratch dir must not be in the worktree"
        );
    }

    #[test]
    fn non_repository_has_no_snapshot() {
        if !git_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let cwd = dir.path();
        fs::write(cwd.join("tracked.txt"), "one\n").expect("write file");
        assert!(!is_git_repository(cwd));
        assert_eq!(head_commit(cwd).expect("head probe"), None);
        let scratch = scratch_dir(cwd, "session-non-repo");
        assert_eq!(
            create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint")
                .expect("snapshot in a non-repo is a no-op"),
            None
        );
    }

    #[test]
    fn head_commit_and_clean_worktree_snapshot() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        assert!(is_git_repository(cwd));
        let head = head_commit(cwd).expect("head probe").expect("head exists");
        assert_eq!(head, git_run(cwd, &["rev-parse", "HEAD"]));

        let scratch = scratch_dir(cwd, "session-clean");
        // Clean tracked worktree, no untracked files: nothing to snapshot, so
        // the caller falls back to HEAD.
        assert_eq!(
            create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint").expect("clean"),
            None
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn snapshot_captures_untracked_files() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        fs::write(cwd.join("tracked.txt"), "one modified\n").expect("modify tracked file");
        fs::write(cwd.join("fresh.txt"), "untracked\n").expect("write untracked file");

        let scratch = scratch_dir(cwd, "session-untracked");
        let snapshot = create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint")
            .expect("snapshot")
            .expect("dirty worktree has a snapshot");
        // Stash shape: base, index, and the untracked parent.
        let parents = git_run(cwd, &["rev-list", "--parents", "-n", "1", &snapshot]);
        assert_eq!(
            parents.split_whitespace().count(),
            4,
            "expected a 3-parent stash commit: {parents}"
        );
        assert!(checkpoint_captured_untracked(cwd, &snapshot).expect("untracked probe"));
        let tree = git_run(
            cwd,
            &["ls-tree", "-r", "--name-only", &format!("{snapshot}^3")],
        );
        assert_eq!(tree, "fresh.txt");
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn tracked_only_snapshot_has_no_untracked_parent() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        fs::write(cwd.join("tracked.txt"), "one modified\n").expect("modify tracked file");

        let scratch = scratch_dir(cwd, "session-tracked");
        let snapshot = create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint")
            .expect("snapshot")
            .expect("tracked change has a snapshot");
        // Plain two-parent stash: nothing to recover for untracked files.
        assert!(
            !checkpoint_captured_untracked(cwd, &snapshot).expect("untracked probe"),
            "a tracked-only snapshot must not carry a third parent"
        );
        let listed = Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["cat-file", "-e", &format!("{snapshot}^3")])
            .output()
            .expect("git should be spawnable");
        assert!(!listed.status.success(), "^3 must not exist");
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn refs_are_stored_retained_and_deleted() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        let head = head_commit(cwd).expect("head probe").expect("head exists");
        let session = "session-refs";
        let session_prefix = format!("{CHECKPOINT_REF_PREFIX}/{session}/");

        for run in 1..=3 {
            store_checkpoint_ref(cwd, session, run, &head).expect("store ref");
        }
        // A second session must not be touched by retention or deletion.
        store_checkpoint_ref(cwd, "other-session", 1, &head).expect("store other ref");

        let listed = git_run(
            cwd,
            &["for-each-ref", "--format=%(refname)", &session_prefix],
        );
        assert_eq!(
            listed.lines().collect::<Vec<_>>(),
            vec![
                format!("{CHECKPOINT_REF_PREFIX}/{session}/1"),
                format!("{CHECKPOINT_REF_PREFIX}/{session}/2"),
                format!("{CHECKPOINT_REF_PREFIX}/{session}/3"),
            ]
        );

        retain_checkpoint_refs(cwd, session, &[3]).expect("retain refs");
        assert_eq!(
            git_run(
                cwd,
                &["for-each-ref", "--format=%(refname)", &session_prefix],
            ),
            format!("{CHECKPOINT_REF_PREFIX}/{session}/3")
        );

        delete_checkpoint_refs(cwd, session).expect("delete refs");
        assert_eq!(
            git_run(
                cwd,
                &["for-each-ref", "--format=%(refname)", &session_prefix],
            ),
            ""
        );
        // Deleting again is a no-op.
        delete_checkpoint_refs(cwd, session).expect("delete is idempotent");
        // The other session survived its neighbour's deletion.
        let other_prefix = format!("{CHECKPOINT_REF_PREFIX}/other-session/");
        assert_eq!(
            git_run(cwd, &["for-each-ref", "--format=%(refname)", &other_prefix],),
            format!("{CHECKPOINT_REF_PREFIX}/other-session/1")
        );
        delete_checkpoint_refs(cwd, "other-session").expect("delete other refs");
    }

    #[test]
    fn invalid_session_id_is_rejected() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        let head = head_commit(cwd).expect("head probe").expect("head exists");
        for session in ["", "../escape", "sess/../../evil", "sess ion", "sess\nion"] {
            let error = store_checkpoint_ref(cwd, session, 1, &head).expect_err("must reject");
            assert_eq!(
                error.kind(),
                io::ErrorKind::InvalidInput,
                "session {session:?}"
            );
            assert_eq!(
                delete_checkpoint_refs(cwd, session)
                    .expect_err("must reject")
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                retain_checkpoint_refs(cwd, session, &[1])
                    .expect_err("must reject")
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
        // None of the rejected calls created a ref.
        assert_eq!(
            git_run(
                cwd,
                &["for-each-ref", "--format=%(refname)", CHECKPOINT_REF_PREFIX],
            ),
            ""
        );
    }

    #[test]
    fn restore_rewinds_tracked_and_untracked_files() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        fs::write(cwd.join("tracked.txt"), "checkpoint content\n").expect("write tracked");
        fs::write(cwd.join("fresh.txt"), "checkpoint untracked\n").expect("write untracked");

        let scratch = scratch_dir(cwd, "session-restore");
        let snapshot = create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint")
            .expect("snapshot")
            .expect("dirty worktree has a snapshot");

        // Move on after the checkpoint: edit the tracked file, overwrite the
        // untracked one, and create another untracked file.
        fs::write(cwd.join("tracked.txt"), "after checkpoint\n").expect("edit tracked");
        fs::write(cwd.join("fresh.txt"), "changed untracked\n").expect("edit untracked");
        fs::write(cwd.join("later.txt"), "created later\n").expect("create untracked");

        apply_checkpoint_to_worktree(cwd, &snapshot, CheckpointKind::Stash).expect("restore");

        assert_eq!(
            fs::read_to_string(cwd.join("tracked.txt")).expect("tracked exists"),
            "checkpoint content\n"
        );
        assert_eq!(
            fs::read_to_string(cwd.join("fresh.txt")).expect("untracked file came back"),
            "checkpoint untracked\n"
        );
        assert!(
            !cwd.join("later.txt").exists(),
            "an untracked file created after the checkpoint must be rewound away"
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn restore_refuses_when_head_moved() {
        let Some(dir) = fixture() else { return };
        let cwd = dir.path();
        fs::write(cwd.join("tracked.txt"), "checkpoint content\n").expect("write tracked");
        fs::write(cwd.join("fresh.txt"), "checkpoint untracked\n").expect("write untracked");

        let scratch = scratch_dir(cwd, "session-moved");
        let snapshot = create_worktree_stash_commit(cwd, &scratch, "sontoloyo checkpoint")
            .expect("snapshot")
            .expect("dirty worktree has a snapshot");

        // A commit landed after the checkpoint, so restoring would drop it.
        fs::write(cwd.join("tracked.txt"), "after checkpoint\n").expect("edit tracked");
        git_run(cwd, &["add", "tracked.txt"]);
        git_run(cwd, &["commit", "--quiet", "-m", "after checkpoint"]);
        let head_after = head_commit(cwd).expect("head probe").expect("head exists");
        fs::write(cwd.join("later.txt"), "created later\n").expect("create untracked");

        let error = apply_checkpoint_to_worktree(cwd, &snapshot, CheckpointKind::Stash)
            .expect_err("a moved HEAD must be refused");
        let message = error.to_string();
        assert!(
            message.contains("1 commit was added"),
            "message should count the added commits: {message}"
        );
        assert!(
            message.contains("Cannot restore the workspace"),
            "message should explain the refusal: {message}"
        );

        // Nothing was touched: HEAD, the tracked edit, and the untracked files
        // are all exactly as they were before the refused restore.
        assert_eq!(head_commit(cwd).expect("head probe"), Some(head_after));
        assert_eq!(
            fs::read_to_string(cwd.join("tracked.txt")).expect("tracked exists"),
            "after checkpoint\n"
        );
        assert_eq!(
            fs::read_to_string(cwd.join("fresh.txt")).expect("untracked exists"),
            "checkpoint untracked\n"
        );
        assert_eq!(
            fs::read_to_string(cwd.join("later.txt")).expect("later exists"),
            "created later\n"
        );
        let _ = fs::remove_dir_all(&scratch);
    }
}
