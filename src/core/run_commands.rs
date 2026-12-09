use crate::{FunctionTool, ToolError, create_tool};
use futures::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::Path,
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
#[serde(untagged)]
enum Entry {
    Shell(String),
    Exec {
        command: String,
        #[serde(default)]
        args: Vec<String>,
    },
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Entries {
    One(Entry),
    Many(Vec<Entry>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Batch {
        commands: Entries,
    },
    Single {
        #[serde(alias = "cmd")]
        command: String,
        args: Option<Vec<String>>,
    },
    Bare(Entries),
}
impl Input {
    fn normalize(self) -> Result<Vec<Entry>, ToolError> {
        let entries = match self {
            Self::Batch { commands } | Self::Bare(commands) => commands,
            Self::Single { command, args } => Entries::One(match args {
                Some(args) => Entry::Exec { command, args },
                None => Entry::Shell(command),
            }),
        };
        let list = match entries {
            Entries::One(e) => vec![e],
            Entries::Many(v) => v,
        };
        if !(1..=16).contains(&list.len()) {
            return Err("run_commands requires 1 to 16 commands".into());
        }
        if list.iter().any(|e| match e {
            Entry::Shell(s) | Entry::Exec { command: s, .. } => s.trim().is_empty(),
        }) {
            return Err("Command cannot be blank".into());
        }
        Ok(list)
    }
}

impl Entry {
    fn build(&self) -> (Command, String) {
        let (command, display) = match self {
            Self::Shell(script) => {
                #[cfg(windows)]
                let mut cmd = Command::new("cmd.exe");
                #[cfg(windows)]
                cmd.args(["/D", "/S", "/C"]).raw_arg(script);
                #[cfg(not(windows))]
                let mut cmd = Command::new("/bin/bash");
                #[cfg(not(windows))]
                cmd.args(["--noprofile", "--norc", "-c", script]);
                (cmd, script.clone())
            }
            Self::Exec { command, args } => {
                let mut cmd = Command::new(command);
                cmd.args(args);
                let mut display = command.clone();
                for arg in args {
                    display.push(' ');
                    if arg.contains(char::is_whitespace) || arg.contains('"') {
                        display.push_str(&json!(arg).to_string())
                    } else {
                        display.push_str(arg)
                    }
                }
                (cmd, display)
            }
        };
        let preview = if let Some((i, _)) = display.char_indices().nth(200) {
            format!(
                "{} ... [command truncated; full command is in the tool call input]",
                &display[..i]
            )
        } else {
            display
        };
        (command, preview)
    }
}

/// Opt-in host shell. `cwd` is the starting directory, **not a sandbox**.
/// Commands inherit host permissions and environment; configure tool approval
/// or isolate the host before exposing this tool to untrusted input.
///
/// ```
/// use sontoloyo::{AgentConfig, core::run_commands_tool};
/// let config = AgentConfig {tools: vec![run_commands_tool().arced()], ..Default::default()};
/// ```
pub fn run_commands_tool() -> FunctionTool {
    let shell = if cfg!(windows) {
        "cmd.exe"
    } else {
        "/bin/bash"
    };
    let schema = json!({"type":"object","required":["commands"],"properties":{"commands":{"type":"array","minItems":1,"maxItems":16,"items":{"type":"string"}}}});
    create_tool("run_commands",format!("Run non-interactive {shell} commands in the workspace. Batch only independent commands; put dependent steps or a complete multiline script in one string. Each command has 30 seconds; large output is middle-truncated."),schema,|input:Input,ctx|async move{
        let list=input.normalize()?;
        let cwd=ctx.cwd.unwrap_or_else(||".".into());
        let token=ctx.cancellation_token;
        Ok::<_,ToolError>(stream::iter(list).map(|entry|run(entry,&cwd,&token)).buffered(4).collect::<Vec<_>>().await)
    }).timeout(Duration::from_secs(125)).retryable(false).max_retries(0)
}

async fn run(entry: Entry, cwd: &Path, token: &CancellationToken) -> Value {
    let (mut command, query) = entry.build();
    command
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let executed = tokio::select! {biased;
        _=token.cancelled()=>Err("Command aborted".to_string()),
        r=tokio::time::timeout(Duration::from_secs(30),execute(command))=>match r {Ok(r)=>r.map_err(|e|e.to_string()),Err(_)=>Err("Command timed out after 30000ms".into())},
    };
    match executed {
        Ok((status, result)) if status.success() => {
            json!({"query":query,"result":result,"success":true})
        }
        Ok((status, result)) => {
            let error = status.code().map_or_else(
                || format!("Command terminated: {status}"),
                |n| format!("Command exited with code {n}"),
            );
            let result = if result.is_empty() {
                format!("[{error}]")
            } else {
                format!("[{error}]\n{result}")
            };
            json!({"query":query,"result":result,"success":false,"error":error})
        }
        Err(error) => {
            json!({"query":query,"success":false,"result":"","error":format!("Command failed: {error}")})
        }
    }
}

// On cancellation (including dropping the tool future), kill pipeline members,
// not just the shell. Disarm on normal completion to allow redirected background jobs.
#[cfg(unix)]
struct GroupGuard(Option<nix::unistd::Pid>);
#[cfg(unix)]
impl Drop for GroupGuard {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = nix::sys::signal::killpg(pid, nix::sys::signal::Signal::SIGKILL);
        }
    }
}

async fn execute(mut command: Command) -> std::io::Result<(ExitStatus, String)> {
    let mut child = command.spawn()?;
    #[cfg(unix)]
    let mut group = GroupGuard(child.id().map(|n| nix::unistd::Pid::from_raw(n as i32)));
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (status, output) = tokio::try_join!(child.wait(), capture(stdout, stderr))?;
    #[cfg(unix)]
    {
        group.0 = None;
    }
    Ok((status, output))
}

async fn capture(
    mut stdout: tokio::process::ChildStdout,
    mut stderr: tokio::process::ChildStderr,
) -> std::io::Result<String> {
    use tokio::io::AsyncReadExt;
    let mut output = super::command_capture::CommandCapture::default();
    let (mut a, mut b) = ([0; 8192], [0; 8192]);
    let (mut out_open, mut err_open) = (true, true);
    while out_open || err_open {
        tokio::select! {
            n=stdout.read(&mut a),if out_open=>match n? {0=>out_open=false,n=>output.push_stdout(&a[..n])},
            n=stderr.read(&mut b),if err_open=>match n? {0=>err_open=false,n=>output.push_stderr(&b[..n])},
        }
    }
    Ok(output.finish())
}
