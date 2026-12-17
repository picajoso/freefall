import QtQuick
import Quickshell
import Quickshell.Io

// The window highlight: when Freefall asks "¿Cierro la ventana X?" the user
// has to SEE which window, so this service draws an elegant white light
// around that window's frame — a halo that breathes in and out until the
// question is answered — as one click-through transparent surface per
// screen, next to the bar widget.
//
// The plugin declares this file as its second entry point (kinds
// ["bar-widget", "service"], keepLoaded), so the shell mounts it at startup
// and it survives plugin hot-reloads like the lock screen and the image
// picker do. It reads the same status file through the same StatusSource as
// the bar widget, so the halo shows exactly while the bar shows the phase
// that asks: phase "confirming" or "acting", the file fresh, and a valid
// `target` rectangle in Hyprland global layout coordinates. When the target
// disappears the halo fades out; while it is hidden nothing runs beyond
// StatusSource's file watcher and its one cheap 2 s staleness tick.
Item {
  id: root

  // Injected by the shell's service loader.
  property var shell: null
  property var manifest: null

  // The contract path by default, a plain property like the bar widget's so
  // a test run can point it at a sample file.
  property string statusPath: (Quickshell.env("XDG_RUNTIME_DIR") || "") + "/freefall/status.json"

  StatusSource {
    id: source
    statusPath: root.statusPath
  }

  // The phases in which a target means "this is the window being asked
  // about (or just acted on)". A stale file hides the halo like it hides
  // the bar widget.
  readonly property bool wantsTarget: !source.stale
    && (source.phase === "confirming" || source.phase === "acting")

  // The window rectangle in global layout coordinates, or null. The status
  // file drops the key as soon as the question is answered or the action
  // ends, and the halo follows immediately.
  readonly property var target: root.wantsTarget ? source.status.target : null

  // The label for the pill near the halo's top edge: bounded at the source,
  // elided again here, and markup-neutralized because it rides next to
  // sinks the plugin cannot fix the text format of.
  readonly property string labelText: root.target
    ? source.neutralize(source.elide(root.target.label, 60))
    : ""

  // Hyprland's window rounding, read once at load so the halo's corners
  // match the frame they trace; 10 stands in while Hyprland is not running
  // or the option cannot be read.
  property int rounding: 10

  Process {
    id: roundingProcess
    command: ["hyprctl", "getoption", "decoration:rounding", "-j"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        // {"option": "decoration:rounding", "int": 12}; newer Hyprland may
        // report the option as a string. Anything unparseable keeps 10.
        try {
          var option = JSON.parse(text)
          var value = Number(option.int !== undefined ? option.int : option.str)
          if (isFinite(value) && value >= 0) root.rounding = Math.round(value)
        } catch (e) {
          // keep the fallback
        }
      }
    }
  }

  Component.onCompleted: roundingProcess.running = true

  // One click-through transparent surface per screen. Each maps the target's
  // global coordinates into its own (global minus the screen's x/y), so
  // multi-monitor layouts work: the screen that contains the rect draws the
  // whole halo, a window straddling two outputs lights up on both — each
  // surface clips at its own bounds — and screens the target misses draw
  // nothing at all.
  Variants {
    model: Quickshell.screens
    delegate: Component {
      FreefallGlowWindow {
        required property var modelData
        screen: modelData
        screenInfo: modelData
        target: root.target
        label: root.labelText
        rounding: root.rounding
      }
    }
  }
}
