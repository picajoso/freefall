#!/bin/bash
#
# Escribe archivos de estado de ejemplo para el widget javipas.freefall.
#
#   fake-status.sh <fase|markup>   escribe esa muestra en la ruta del contrato
#                                  ($XDG_RUNTIME_DIR/freefall/status.json)
#   fake-status.sh samples [DIR]   escribe DIR/<fase>.json para todas las fases
#                                  más markup.json (por defecto
#                                  $XDG_RUNTIME_DIR/freefall/samples)
#
# Cada archivo se escribe atómicamente (tmp + mv) con un ts recién generado,
# igual que Freefall, así la lógica de staleness del widget lo ve vivo. Los
# textos son reales para una demo: "abrir Firefox y buscar una receta de
# pasta". La muestra markup lleva "<img src=x onerror=alert(1)> & <b>...</b>"
# para probar que el widget nunca interpreta el texto como HTML.

set -euo pipefail

PHASES="idle listening hearing thinking acting speaking confirming stopped"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
CONTRACT_PATH="$RUNTIME_DIR/freefall/status.json"

usage() {
  sed -n '3,15p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

# Textos de ejemplo por fase (fuente única para los dos modos).
partial_for() { [[ "$1" == "hearing" || "$1" == "markup" ]] && echo "abre firefox y busca una receta de pasta" || echo ""; }
task_for() {
  case "$1" in
    thinking|acting|speaking) echo "abrir Firefox y buscar una receta de pasta" ;;
    confirming) echo "abrir Firefox" ;;
    *) echo "" ;;
  esac
}
action_for() { [[ "$1" == "acting" ]] && echo "click 950 57" || echo ""; }
say_for() {
  case "$1" in
    speaking) echo "Ya abrí Firefox, ¿busco la receta?" ;;
    confirming) echo "¿Abro Firefox y busco la receta?" ;;
    *) echo "" ;;
  esac
}
result_for() { [[ "$1" == "stopped" ]] && echo "stopped" || echo ""; }

# emit_sample <ruta> <fase>; "markup" es una fase de oído (la muestra usa
# phase "hearing", válida) con texto con forma de markup para probar
# Text.PlainText y el escape del botón.
emit_sample() {
  local path="$1" phase="$2" dir tmp
  local partial task action say result written_phase="$phase"
  partial=$(partial_for "$phase")
  task=$(task_for "$phase")
  action=$(action_for "$phase")
  say=$(say_for "$phase")
  result=$(result_for "$phase")
  if [[ "$phase" == "markup" ]]; then
    written_phase="hearing"
    partial="<img src=x onerror=alert(1)> & <b>negrita</b>"
  fi
  dir=$(dirname "$path")
  tmp="$path.tmp"
  mkdir -p "$dir"
  chmod 700 "$dir"
  jq -n --argjson ts "$(date +%s.%N)" --argjson pid "$$" --arg phase "$written_phase" \
    --arg partial "$partial" --arg task "$task" --arg action "$action" \
    --arg say "$say" --arg result "$result" \
    '{v: 1, ts: $ts, pid: $pid, phase: $phase, lang: "es",
      partial: $partial, task: $task, action: $action, say: $say, result: $result}' \
    > "$tmp"
  mv "$tmp" "$path"
  echo "escrito: $path"
}

case "${1:-}" in
  ""|help|--help|-h) usage "${1:-2}" ;;
  samples)
    dir="${2:-$RUNTIME_DIR/freefall/samples}"
    for phase in $PHASES markup; do
      emit_sample "$dir/$phase.json" "$phase"
    done
    echo
    echo "listo: mira una fase con"
    echo "  omarchy agent look plugin tools/omarchy-plugin/javipas.freefall --set statusPath=$dir/hearing.json"
    ;;
  markup)
    emit_sample "$CONTRACT_PATH" "markup"
    ;;
  *)
    found=0
    for phase in $PHASES; do
      [[ "$1" == "$phase" ]] && found=1
    done
    if [[ $found == 0 ]]; then
      echo "fase desconocida: $1 (usa: $PHASES, markup, samples)" >&2
      exit 2
    fi
    emit_sample "$CONTRACT_PATH" "$1"
    ;;
esac
