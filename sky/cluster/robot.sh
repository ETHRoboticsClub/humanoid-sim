#!/usr/bin/env bash
# Which cloud project and cluster a robot description owns.
# V1 and G1 keep the projects they already use. Any other description gets its
# own names so its volumes and instance cannot mix with either of them.

slug_for() {
  local slug
  slug="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9' '-')"
  slug="${slug#-}"
  slug="${slug%-}"
  while [[ "$slug" == *--* ]]; do
    slug="${slug//--/-}"
  done
  printf '%s\n' "$slug"
}

compose_project_for() {
  local robot="${1:-g1_29dof_with_hand_rev_1_0_description}"
  case "$robot" in
    v1_description) printf '%s\n' v1-l40s ;;
    g1_29dof_with_hand_rev_1_0_description) printf '%s\n' g1-l40s ;;
    "")
      echo "A robot description is required." >&2
      return 2
      ;;
    *)
      printf '%s\n' "$(slug_for "$robot")-sim"
      ;;
  esac
}

cluster_name_for() {
  local robot="${1:-g1_29dof_with_hand_rev_1_0_description}"
  case "$robot" in
    v1_description) printf '%s\n' ethrc-v1 ;;
    g1_29dof_with_hand_rev_1_0_description) printf '%s\n' ethrc-g1 ;;
    "")
      echo "A robot description is required." >&2
      return 2
      ;;
    *)
      printf '%s\n' "ethrc-$(slug_for "$robot")"
      ;;
  esac
}
