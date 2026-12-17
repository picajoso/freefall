import QtQuick
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons

// One screen's half of the window highlight: a full-screen, fully
// transparent, click-through Overlay surface that draws a white halo around
// the target window's frame when the rect overlaps this screen. The dock's
// move preview is the same kind of surface: Overlay layer, no keyboard
// focus, no exclusive zone, and an empty mask so every click passes
// through to the windows underneath.
//
// The surface is the screen itself, so anything drawn outside it is clipped
// by the surface — a target straddling two outputs lights up its part of
// each, and screens the target misses stay hidden (visible: false) instead
// of wasting a frame.
PanelWindow {
  id: window

  // The Quickshell screen info this surface belongs to: its global layout
  // x/y and size, used to map the target's global coordinates into this
  // screen's local ones.
  property var screenInfo: null

  // The target rect in Hyprland global layout coordinates, or null; the
  // label for the pill near the halo's top edge, already bounded, elided,
  // and markup-neutralized by Highlight.qml; Hyprland's window rounding.
  property var target: null
  property string label: ""
  property int rounding: 10

  // How far the halo sits outside the window frame (the inset) and how far
  // its soft glow reaches beyond that (the glow reach).
  readonly property real inset: 4
  readonly property real glowReach: 12

  // This screen's bounds in the same global coordinates the target uses.
  readonly property real sx: screenInfo ? screenInfo.x : 0
  readonly property real sy: screenInfo ? screenInfo.y : 0
  readonly property real sw: screenInfo ? screenInfo.width : width
  readonly property real sh: screenInfo ? screenInfo.height : height

  // Does the target rect overlap this screen at all?
  readonly property bool overlaps: !!target && sw > 0 && sh > 0
    && target.x < sx + sw && target.x + target.w > sx
    && target.y < sy + sh && target.y + target.h > sy

  // The target mapped into this screen's local coordinates and outset by
  // the inset, so the sharp border traces just outside the window frame.
  readonly property real lx: target ? target.x - sx - inset : 0
  readonly property real ly: target ? target.y - sy - inset : 0
  readonly property real lw: target ? target.w + 2 * inset : 0
  readonly property real lh: target ? target.h + 2 * inset : 0

  // The halo is present while the target says so. The fade keeps the
  // surface mapped until the fade-out finishes, so hiding is a soft exit
  // rather than a blink.
  readonly property bool shown: overlaps
  visible: shown || fade.opacity > 0
  color: "transparent"
  WlrLayershell.namespace: "freefall-window-highlight"
  WlrLayershell.layer: WlrLayer.Overlay
  WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
  exclusionMode: ExclusionMode.Ignore
  mask: Region {}
  anchors { top: true; bottom: true; left: true; right: true }

  // The fade wrapper: 180 ms OutCubic in, 120 ms out — the shell's own
  // entrance and exit lengths, through Style.duration() so animations off
  // means appear and disappear at once. Nothing scales: the halo appears in
  // place around the frame it marks, never from a point.
  Item {
    id: fade
    anchors.fill: parent
    opacity: window.shown ? 1 : 0
    Behavior on opacity {
      NumberAnimation {
        duration: window.shown ? Style.duration(180) : Style.duration(120)
        easing.type: Easing.OutCubic
      }
    }

    // The breathing halo: three concentric rounded outlines — a sharp 3 px
    // white border tracing the frame, then two thinner, fainter rings
    // stepping outward, so the light fades into the desktop instead of
    // ending at a hard edge. Every corner radius is the window rounding
    // plus that ring's distance from the frame, keeping them concentric
    // with Hyprland's own rounding.
    Item {
      id: breath
      x: window.lx - window.glowReach
      y: window.ly - window.glowReach
      width: window.lw + 2 * window.glowReach
      height: window.lh + 2 * window.glowReach
      // The steady value while animations are off or the animation is not
      // running: mid-range, so the toggle never snaps to a full or empty
      // glow.
      opacity: 0.7

      Rectangle {
        anchors.fill: parent
        radius: window.rounding + window.inset + window.glowReach
        color: "transparent"
        border.color: "white"
        border.width: 1
        opacity: 0.18
      }

      Rectangle {
        anchors.fill: parent
        anchors.margins: window.glowReach / 2
        radius: window.rounding + window.inset + window.glowReach / 2
        color: "transparent"
        border.color: "white"
        border.width: 2
        opacity: 0.4
      }

      Rectangle {
        anchors.fill: parent
        anchors.margins: window.glowReach
        radius: window.rounding + window.inset
        color: "transparent"
        border.color: "white"
        border.width: 3
        opacity: 0.95
      }

      // Breathing: opacity 0.35 <-> 1.0, ~1.2 s per half cycle, symmetric
      // InOutSine — constant ambient motion is the one place a symmetric
      // curve is right. Style.duration() wraps every duration, and the
      // animation does not run with animations off: the glow holds steady
      // instead of stepping through zero-length frames.
      SequentialAnimation {
        running: window.shown && !Style.reduceMotion
        loops: Animation.Infinite
        onRunningChanged: if (!running) breath.opacity = 0.7
        NumberAnimation {
          target: breath
          property: "opacity"
          from: 0.35
          to: 1.0
          duration: Style.duration(1200)
          easing.type: Easing.InOutSine
        }
        NumberAnimation {
          target: breath
          property: "opacity"
          from: 1.0
          to: 0.35
          duration: Style.duration(1200)
          easing.type: Easing.InOutSine
        }
      }
    }

    // The optional pill with the window's name near the halo's top edge. It
    // does not breathe — a name pulsing in and out of readability is worse
    // than no name — it only fades with the halo, and it is clamped inside
    // the screen so a window at an edge keeps its label reachable. The text
    // is untrusted: Highlight.qml bounds and elides it, neutralizes markup,
    // and it renders PlainText here.
    Rectangle {
      id: pill
      visible: window.label !== "" || fade.opacity > 0
      readonly property real margin: Style.space(6)
      readonly property real padX: Style.space(8)
      readonly property real padY: Style.space(3)
      readonly property real edgeGap: Style.space(4)
      readonly property real textCap: Math.max(0, window.sw - 2 * margin)
      width: Math.min(caption.implicitWidth, textCap) + 2 * padX
      height: caption.implicitHeight + 2 * padY
      x: {
        var centerX = window.lx + window.lw / 2
        var want = centerX - width / 2
        return Math.max(margin, Math.min(want, window.sw - width - margin))
      }
      y: {
        // Above the frame when there is room, otherwise just inside its
        // top edge; clamped to the screen either way.
        var above = window.ly - edgeGap - height
        var y = above >= margin ? above : window.ly + window.inset + edgeGap
        return Math.max(margin, Math.min(y, window.sh - height - margin))
      }
      radius: height / 2
      color: Commons.Color.popups.background
      border.color: "white"
      border.width: 1

      Text {
        id: caption
        textFormat: Text.PlainText
        text: window.label
        color: Commons.Color.popups.text
        font.family: Style.font.family
        font.pixelSize: Style.font.caption
        elide: Text.ElideRight
        width: Math.min(implicitWidth, pill.textCap)
        anchors.verticalCenter: parent.verticalCenter
        anchors.horizontalCenter: parent.horizontalCenter
      }
    }
  }
}
