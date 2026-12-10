# Publishing `loccle` to crates.io

This guide describes how to publish the `loccle` crate to [crates.io](https://crates.io), covering account setup, pre-release checks, publishing, follow-up releases, and optional CI automation.

---

## 1. Prerequisites

Make sure the following are ready before publishing:

1. **GitHub & crates.io Account**
   - Sign in to [crates.io](https://crates.io) with your GitHub account.
   - **Verify your email address** under **Account Settings → Profile**. crates.io requires a verified email before you can publish.
2. **Rust Toolchain**
   - Ensure your Rust version meets the minimum `rust-version` in `Cargo.toml` (`1.85` or newer, edition `2024`).
   ```bash
   rustc --version
   cargo --version
   ```
3. **Crate Name Availability (first release only)**
   - Check `https://crates.io/crates/loccle` to confirm the crate name `loccle` is not already taken.

---

## 2. Authenticate with crates.io

1. Go to **crates.io → Account Settings → API Tokens → New Token**.
2. Name the token (for example, `loccle-local-publish`), set an expiration, and grant the required scopes:
   - `publish-new` — required for publishing a new crate for the first time.
   - `publish-update` — required for publishing subsequent versions.
   - `yank` — optional, if you need to yank a release later.
3. Save the token locally:
   ```bash
   cargo login
   ```
   Paste the API token when prompted and press Enter. Cargo stores it in `~/.cargo/credentials.toml`.

> **Security:** Never commit API tokens into the repository or store them in tracked files.

---

## 3. Pre-Publish Checklist

Verify the following before packaging and uploading:

### a. `Cargo.toml` Metadata
Review the `[package]` metadata in `Cargo.toml`:
- `name = "loccle"`
- `version` follows [Semantic Versioning (SemVer)](https://semver.org/) (e.g., `0.1.0`)
- `description`, `license` (`MIT`), `readme` (`README.md`), `repository`, `documentation`
- `keywords` (at most 5) and valid `categories` recognized by crates.io
- `exclude` — make sure internal or sensitive files are excluded from the `.crate` archive. Currently `Cargo.toml` excludes:
  ```toml
  exclude = [".env", ".env.example", "target/*", "PLAN.md", "AGENTS.md"]
  ```
  Add files such as `PUBLISHING.md` or `task.md` to `exclude` if you do not want them bundled in the published tarball.

### b. Clean Git Working Tree
Cargo refuses to run `cargo publish` if there are uncommitted changes. Verify your working tree is clean:
```bash
git status
```
Commit all intended release changes rather than using `--allow-dirty`.

### c. License & README
- Confirm `LICENSE` exists and matches `license = "MIT"` in `Cargo.toml`.
- Ensure code snippets in `README.md` compile cleanly, as they are executed as doctests.

---

## 4. Verify Build, Tests, Docs, and Package

Run the following checks in order before publishing:

### a. Formatting & Lints
```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
```

### b. Test Across Feature Combinations
Because `loccle` defines `default = ["core"]` and an optional `sqlite` feature, test every relevant combination:
```bash
cargo test --no-default-features
cargo test
cargo test --all-features
cargo test --doc --all-features
```

### c. Documentation Build (`docs.rs`)
`Cargo.toml` configures `[package.metadata.docs.rs]` with `all-features = true`. Verify documentation builds without warnings:
```bash
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

### d. Inspect Packaged Files
Confirm no sensitive (e.g., `.env`) or unintended files are included in the `.crate` archive:
```bash
cargo package --list
```

### e. Dry-Run Publish
Verify packaging and compilation from the generated tarball without uploading:
```bash
cargo publish --dry-run
```
Once all checks pass, the crate is ready to publish.

---

## 5. Publish to crates.io

Upload the crate:
```bash
cargo publish
```

After a successful publish:

1. **Tag the Release & Push to GitHub**
   Match the tag to `version` in `Cargo.toml`:
   ```bash
   git tag -a v0.1.0 -m "Release v0.1.0"
   git push origin main --follow-tags
   ```
2. **Create a GitHub Release** (optional, recommended) on tag `v0.1.0` with release notes.
3. **Verify the Release**
   - Check the crate page at `https://crates.io/crates/loccle`.
   - Wait a few minutes and verify the documentation build at `https://docs.rs/loccle`.

---

## 6. Subsequent Releases & Yanking

### Publishing Updates
Published versions on crates.io are **immutable** (they cannot be overwritten or deleted). To release an update:

1. Bump `version` in `Cargo.toml` following SemVer:
   - **Patch** (`0.1.0` → `0.1.1`): backwards-compatible bug fixes.
   - **Minor** (`0.1.0` → `0.2.0`): new features (for `0.x`, breaking changes also bump the minor version).
   - **Major** (`1.0.0` → `2.0.0`): breaking changes to the public API.
2. Commit the version bump (and updated `Cargo.lock` if applicable).
3. Re-run all verification steps in **Section 4** (`fmt`, `clippy`, `test`, `doc`, `package --list`, `publish --dry-run`).
4. Run `cargo publish`, then create and push the new git tag (`vX.Y.Z`).

### Yanking a Bad Release
If a published version contains a critical bug or security issue, yank it so new builds do not resolve to it:
```bash
cargo yank --version 0.1.0
```
To undo a yank:
```bash
cargo yank --version 0.1.0 --undo
```
> **Note:** Yanking does not delete the crate from crates.io and will not break existing projects that already lock that version in `Cargo.lock`.

---

## 7. Automating Releases with GitHub Actions (Optional)

You can automate publishing when pushing a `v*.*.*` tag by adding `.github/workflows/release.yml`:

```yaml
name: Publish to crates.io

on:
  push:
    tags:
      - "v*.*.*"

jobs:
  publish:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: dtolnay/rust-toolchain@stable
        with:
          components: rustfmt, clippy

      - name: Check formatting & lints
        run: |
          cargo fmt --check
          cargo clippy --all-targets --all-features -- -D warnings

      - name: Run tests
        run: |
          cargo test --no-default-features
          cargo test
          cargo test --all-features
          cargo test --doc --all-features

      - name: Publish crate
        env:
          CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}
        run: cargo publish
```

Add `CARGO_REGISTRY_TOKEN` under **GitHub Repository → Settings → Secrets and variables → Actions**. Alternatively, configure crates.io **Trusted Publishing** to avoid storing long-lived API tokens in GitHub Secrets.

---

## 8. Common Troubleshooting

| Issue | Cause | Resolution |
| :--- | :--- | :--- |
| `A verified email address is required` | crates.io account email is not verified | Verify your email in crates.io Account Settings |
| `crate version ... is already uploaded` | The version in `Cargo.toml` was already published | Bump `version` in `Cargo.toml` and commit |
| `files in the working directory contain changes that were not yet committed` | Modified or untracked files exist in the repo | Commit changes, or add irrelevant files to `.gitignore` / `exclude` |
| `.env` or internal files appear in `cargo package --list` | File is missing from `exclude` in `Cargo.toml` | Add the file path to `package.exclude` in `Cargo.toml` |
| `docs.rs` build fails | Feature or target fails to compile in the docs.rs environment | Test locally with `cargo doc --no-deps --all-features` and inspect build logs on `docs.rs/crate/loccle` |
