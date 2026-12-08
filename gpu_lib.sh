# shared: pick a GPU with no other users, within eric's 2-GPU cap (NEW_GPU=1: not one eric already uses)
pick_gpu() {
  local apps; apps=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)
  local eric_uuids other_uuids
  eric_uuids=$(echo "$apps" | while IFS=', ' read -r pid uuid; do [ -n "$pid" ] && [ "$(ps -o user= -p "$pid" | tr -d ' ')" = eric ] && echo "$uuid"; done | sort -u)
  other_uuids=$(echo "$apps" | while IFS=', ' read -r pid uuid; do [ -n "$pid" ] || continue; u=$(ps -o user= -p "$pid" | tr -d ' '); [ "$u" != eric ] && echo "$uuid"; done | sort -u)
  local n_eric; n_eric=$(echo -n "$eric_uuids" | grep -c . || true)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    echo "$other_uuids" | grep -q "$uuid" && continue          # another user is on it
    if echo "$eric_uuids" | grep -q "$uuid"; then
      [ -n "${NEW_GPU:-}" ] && continue                         # NEW_GPU=1: want a GPU eric isn't on yet
    else
      [ "$n_eric" -ge 2 ] && continue                          # would exceed eric's 2-GPU cap
      [ "$mem" -gt 2000 ] && continue                          # unexplained memory in use
    fi
    echo "$idx"; break
  done
}
