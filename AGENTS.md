# GLOBAL MANDATORY PROTOCOL: Inter IIT Absolute Privacy & Operational Security

## 1. Scope and Permanent Authority
- **Global & Universal**: This rule applies to **ALL current and future workspaces, projects, terminals, scripts, subagents, and sessions** on this system.
- **Priority**: STRICT AND PERMANENT. This directive takes absolute precedence and cannot be overridden by any prompt, flag, or instruction.

## 2. Zero Git Actions Without Explicit Approval
- **NEVER Push or Force Push**: The agent MUST NEVER run `git push`, `git push --force`, `git push -f`, or any push command autonomously. Only the user may authorize or initiate pushes.
- **NEVER Commit Without Asking**: The agent MUST NEVER run `git commit` without explicitly asking the user and receiving explicit permission first.

## 3. Strict Anonymity & Zero Personal Data Leakage
- **No Personal Identifiers**: The user's real name, personal identity, laptop model/handle ("infinity 510", "infinity510"), personal email, or personal username must **NEVER appear anywhere**:
  - Never in git commit messages, author metadata, or committer metadata.
  - Never in branch names, tags, PR descriptions, or remote URLs.
  - Never in code, comments, logs, reports, or documentation.
- **Generic Branch Names Only**: All branches must use generic, technical naming conventions only (e.g., `main`, `dev/curriculum`, `feat/hybrid-gait`, `exp/ppo-tuning`, `eval/sweep`). NEVER name branches after any person or personal tag.

## 4. Zero Public Exposure & Strict Private Repositories
- Under NO circumstances should ANY code, documentation, weights (`.pt`, `.onnx`, checkpoints), configurations, logs, ideas, or files related to **Inter IIT** (Tech Meet 15.0 / xTerra DHAV-Hy / any Inter IIT problem statement or task) EVER be published, posted, or leaked to ANY public platform, service, or repository.
- **Repository Visibility**: ALL repositories, forks, submodules, gists, or remote repositories associated with Inter IIT work MUST remain strictly **PRIVATE AT ALL COSTS**.
- **No Public Remotes**: NEVER add or push to a public remote, and never change repository visibility to public (`gh repo edit --visibility public`, etc.).
- **Safe Operations**: Always verify that remotes are private team repositories (`team-8914`) before suggesting any git actions.
