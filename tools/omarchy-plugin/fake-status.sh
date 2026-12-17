#!/bin/bash
#
# Escribe archivos de estado de ejemplo para el widget javipas.freefall.
#
#   fake-status.sh <fase|markup|confirming-target|no-wake>
#                                  escribe esa muestra en la ruta del contrato
#                                  ($XDG_RUNTIME_DIR/freefall/status.json)
#   fake-status.sh samples [DIR]   escribe DIR/<fase>.json para todas las fases
#                                  más markup.json, confirming-target.json y
#                                  no-wake.json (por defecto
#                                  $XDG_RUNTIME_DIR/freefall/samples)
#
# Cada archivo se escribe atómicamente (tmp + mv) con un ts recién generado,
# igual que Freefall, así la lógica de staleness del widget lo ve vivo. Los
# textos son reales para una demo: "abrir Firefox y buscar una receta de
# pasta". La muestra markup lleva "<img src=x onerror=alert(1)> & <b>...</b>"
# para probar que el widget nunca interpreta el texto como HTML. La muestra
# confirming-target escribe la fase "confirming" con un target válido sobre la
# ventana enfocada actual, para probar el resaltado de ventana del overlay.
# La muestra no-wake escribe la fase "listening" con las palabras que le
# faltaron la palabra clave y su hint, para probar que la barra las muestra.

set -euo pipefail

PHASES="idle listening hearing thinking acting speaking confirming stopped"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
CONTRACT_PATH="$RUNTIME_DIR/freefall/status.json"

usage() {
  sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//'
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

# El prompt de respuesta mientras hay una pregunta abierta: toda muestra de
# fase confirming la lleva (la respuesta bulk «sí a todas», para probar el
# recorte de la barra); las demás fases no llevan prompt (cadena vacía = la
# clave sale del documento). Se busca por la fase ESCRITA (confirming), no
# por el nombre de la muestra.
prompt_for() { [[ "$1" == "confirming" ]] && echo "sí / no / sí a todas" || echo ""; }

# El hint de palabra clave faltante (muestra no-wake): la barra lo muestra
# después de las palabras oídas, como el prompt de respuesta. Cadena vacía =
# la clave sale del documento (el resto de las fases no llevan hint).
hint_for() { [[ "$1" == "no-wake" ]] && echo "empieza con «Freefall»" || echo ""; }

# Rectángulo de la ventana enfocada actual en coordenadas globales de
# Hyprland (las at/size de `hyprctl activewindow -j`, la misma espacio que
# usan los at/size de `hyprctl clients -j`), para el campo target del
# contrato. Si Hyprland no responde o no hay ventana enfocada, un rectángulo
# de ejemplo para que la muestra siga siendo utilizable.
target_json_for() {
  local win
  win=$(hyprctl activewindow -j 2>/dev/null) || win=""
  if [[ -n "$win" ]] && jq -e '((.at | length) >= 2) and ((.size | length) >= 2)' \
      >/dev/null 2>&1 <<<"$win"; then
    jq -n --argjson win "$win" \
      '{x: ($win.at[0] // 0), y: ($win.at[1] // 0),
        w: ($win.size[0] // 0), h: ($win.size[1] // 0),
        label: (if ($win.title // "") != "" then $win.title
                elif ($win.class // "") != "" then $win.class
                else "ventana" end | .[0:60])}'
  else
    echo '{"x": 200, "y": 150, "w": 800, "h": 500, "label": "ventana de ejemplo"}'
  fi
}

# emit_sample <ruta> <fase>; "markup" es una fase de oído (la muestra usa
# phase "hearing", válida) con texto con forma de markup para probar
# Text.PlainText y el escape del botón. "confirming-target" es una pregunta
# confirming CON target (la fase escrita sigue siendo "confirming"); los
# textos de ejemplo se buscan por la fase ESCRITA, no por el nombre de la
# muestra, para que confirming-target traiga la pregunta y la tarea reales.
# "no-wake" es una frase FINAL que le faltó la palabra clave: phase
# "listening", las palabras oídas en partial y su hint (la muestra busca por
# su nombre, no por la fase escrita).
emit_sample() {
  local path="$1" phase="$2" dir tmp target="null"
  local partial task action say result prompt hint written_phase base_phase
  written_phase="$phase"
  base_phase="$phase"
  [[ "$phase" == "markup" ]] && base_phase="hearing"
  [[ "$phase" == "confirming-target" ]] && base_phase="confirming"
  partial=$(partial_for "$base_phase")
  task=$(task_for "$base_phase")
  action=$(action_for "$base_phase")
  say=$(say_for "$base_phase")
  result=$(result_for "$base_phase")
  prompt=$(prompt_for "$base_phase")
  hint=$(hint_for "$phase")
  if [[ "$phase" == "markup" ]]; then
    written_phase="hearing"
    partial="<img src=x onerror=alert(1)> & <b>negrita</b>"
  fi
  if [[ "$phase" == "no-wake" ]]; then
    written_phase="listening"
    partial="y entonces sube el volumen"
  fi
  if [[ "$phase" == "confirming-target" ]]; then
    written_phase="confirming"
    target=$(target_json_for)
  fi
  dir=$(dirname "$path")
  tmp="$path.tmp"
  mkdir -p "$dir"
  chmod 700 "$dir"
  jq -n --argjson ts "$(date +%s.%N)" --argjson pid "$$" --arg phase "$written_phase" \
    --arg partial "$partial" --arg task "$task" --arg action "$action" \
    --arg say "$say" --arg result "$result" --arg prompt "$prompt" --arg hint "$hint" \
    --argjson target "$target" \
    '{v: 1, ts: $ts, pid: $pid, phase: $phase, lang: "es",
      partial: $partial, task: $task, action: $action, say: $say, result: $result}
     + (if $target == null then {} else {target: $target} end)
     + (if $prompt == "" then {} else {prompt: $prompt} end)
     + (if $hint == "" then {} else {hint: $hint} end)' \
    > "$tmp"
  mv "$tmp" "$path"
  echo "escrito: $path"
}

case "${1:-}" in
  help|--help|-h) usage 0 ;;
  "") usage 2 ;;
  samples)
    dir="${2:-$RUNTIME_DIR/freefall/samples}"
    for phase in $PHASES markup confirming-target no-wake; do
      emit_sample "$dir/$phase.json" "$phase"
    done
    echo
    echo "listo: mira una fase con"
    echo "  omarchy agent look plugin tools/omarchy-plugin/javipas.freefall --set statusPath=$dir/hearing.json"
    echo
    echo "el resaltado de ventana no se puede previsualizar con agent look"
    echo "(solo dibuja el widget de barra); pruébalo en vivo con:"
    echo "  $0 confirming-target"
    ;;
  markup)
    emit_sample "$CONTRACT_PATH" "markup"
    ;;
  confirming-target)
    emit_sample "$CONTRACT_PATH" "confirming-target"
    ;;
  no-wake)
    emit_sample "$CONTRACT_PATH" "no-wake"
    ;;
  *)
    found=0
    for phase in $PHASES; do
      [[ "$1" == "$phase" ]] && found=1
    done
    if [[ $found == 0 ]]; then
      echo "fase desconocida: $1 (usa: $PHASES, markup, confirming-target, no-wake, samples)" >&2
      exit 2
    fi
    emit_sample "$CONTRACT_PATH" "$1"
    ;;
esac
