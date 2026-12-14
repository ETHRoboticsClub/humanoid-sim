#!/usr/bin/env bash
# The instance receives the committed revision. A dirty worktree stays on this
# machine: untracked files and a submodule checked out at another commit are
# not part of the deployment.

prepare_deploy_root() {
  local repo="$1"
  if [[ -z "$(git -C "$repo" status --porcelain --untracked-files=all)" ]]; then
    printf '%s\n' "$repo"
    return
  fi
  local revision work
  revision="$(git -C "$repo" rev-parse HEAD)"
  work="$repo/.work/session-$revision"
  mkdir -p "$repo/.work"
  if [[ ! -e "$work/.git" ]]; then
    git -C "$repo" worktree add --detach "$work" "$revision" >&2 || return 1
  else
    git -C "$work" checkout --detach "$revision" >&2 || return 1
  fi
  git -C "$work" submodule update --init --recursive >&2 || return 1
  local line
  while IFS= read -r line; do
    [[ "$line" == " "* ]] || {
      echo "Committed checkout $work has a submodule that is not at its recorded commit." >&2
      return 1
    }
  done < <(git -C "$work" submodule status --recursive)
  if [[ -n "$(git -C "$work" status --porcelain --untracked-files=all)" ]]; then
    echo "Committed checkout $work is not clean." >&2
    return 1
  fi
  echo "Deploying $revision. Uncommitted files in this checkout stay on this machine." >&2
  printf '%s\n' "$work"
}
