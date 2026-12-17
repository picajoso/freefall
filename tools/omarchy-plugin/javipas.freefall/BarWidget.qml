import QtQuick
import Quickshell
import qs.Commons
import qs.Ui
import qs.Commons as Commons

// Freefall's live status in the bar, the way Skydive shows its transcript
// bubbles: an icon per phase plus the text Freefall is working with right
// now — the partial transcript while hearing, the task while thinking or
// acting, the spoken line while speaking. A left click opens a card with the
// full task, last action, last say, result and language.
//
// The status comes from the file Freefall writes at
// $XDG_RUNTIME_DIR/freefall/status.json; reading it, validating it, and
// deciding when it has gone stale lives in StatusSource.qml, shared with the
// Service.qml service that lights up the window Freefall asks about. When
// the file is missing, unparseable, or stale, the widget hides entirely.
//
// Every string in the file comes from speech and the model, so all of it is
// untrusted: types are validated, strings are bounded to 200 chars, the
// plugin's own Text items render Text.PlainText, and the two sinks whose text
// format the plugin cannot set (WidgetButton's label, the bar tooltip) get
// markup-neutralized text first.
BarWidget {
  id: root
  moduleName: "javipas.freefall"

  // A plain property, not derived, so `omarchy agent look plugin --set
  // statusPath=...` can point the widget at a sample file to look at each
  // phase. Defaults to the contract path.
  property string statusPath: (Quickshell.env("XDG_RUNTIME_DIR") || "") + "/freefall/status.json"

  // The widget's own instance of the shared parser: its file watcher and its
  // one cheap 2 s staleness tick keep running while the widget is hidden, so
  // a restarted Freefall reappears on its own.
  StatusSource {
    id: source
    statusPath: root.statusPath
  }

  readonly property var status: source.status
  readonly property string phase: source.phase

  // The bar's character budget: the button elides barText() to this width so
  // the bar stays a bar. A confirming question's answer prompt shares it —
  // the question is the part that gives way, the short prompt is always
  // fully visible.
  readonly property int barBudget: 60

  // The answer hint speaks the SESSION's language, not the Omarchy UI
  // language: the prompt words it prefixes come from the status file's `lang`
  // (the session), so the hint must match them or the bar mixes languages
  // (system English + session Spanish showed «— respond: sí / no»). This one
  // string is deliberately off the Omarchy catalog; everything else stays on
  // it. Freefall's sessions are es or en, so two strings cover it.
  readonly property var respondHint: ({ es: "— responde: ", en: "— say: " })

  // Stale when the writer stopped refreshing (a crash without a clean exit),
  // or the file is missing, unreadable, or not the shape of the contract.
  readonly property bool stale: source.stale

  onStaleChanged: if (root.stale) root.popupOpen = false

  visible: !root.stale
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  // Nerd Font md- glyphs (Material Design), past U+FFFF, so written as
  // \u{} escapes. The md- set has no single "microphone with sound waves",
  // so hearing pairs the microphone with md-waves; WidgetButton draws the
  // pair as part of its label.
  readonly property var glyphs: ({
    idle: "\u{F036C}",              // md-microphone
    listening: "\u{F036C}",         // md-microphone
    hearing: "\u{F036C}\u{F078D}",  // md-microphone + md-waves
    thinking: "\u{F09D1}",          // md-brain
    acting: "\u{F0CFD}",            // md-cursor_default_click
    speaking: "\u{F057E}",          // md-volume_high
    confirming: "\u{F02D7}",        // md-help_circle
    stopped: "\u{F036D}"            // md-microphone_off
  })
  readonly property string glyph: root.glyphs[root.phase] || ""

  // What the bar shows: the phase's live text (partial while hearing, task
  // while thinking or acting, say while speaking), falling back to the phase
  // name, so the bar never goes blank mid-session.
  function phaseName() {
    switch (root.phase) {
      case "listening": return strings.t("phase.listening")
      case "hearing": return strings.t("phase.hearing")
      case "thinking": return strings.t("phase.thinking")
      case "acting": return strings.t("phase.acting")
      case "speaking": return strings.t("phase.speaking")
      case "confirming": return strings.t("phase.confirming")
      case "idle": return strings.t("phase.idle")
      case "stopped": return strings.t("phase.stopped")
      default: return ""
    }
  }

  function barText() {
    var s = root.status
    var text = ""
    if (root.phase === "hearing") text = s.partial
    else if (root.phase === "thinking" || root.phase === "acting") text = s.task
    else if (root.phase === "speaking") text = s.say
    else if (root.phase === "confirming" && s.prompt !== "") {
      // A question is open and the file says what to answer: the question,
      // elided to leave room, plus the hint in the SESSION's language
      // («— responde: sí / no»). The prompt is short and always fully
      // visible; the question is what gives way.
      var hint = root.respondHint[s.lang === "es" ? "es" : "en"] + s.prompt
      var room = root.barBudget - hint.length - 1  // the space between them
      return root.elide(s.say, Math.max(room, 8)) + " " + hint
    }
    if (s.hint !== "") {
      // A wake-word miss is visible (Task N): the heard words (in partial)
      // plus the hint the writer sent in the session's language
      // («empieza con «Freefall»»), ~4 s after the miss. The hint is short
      // and always fully visible; the words are what gives way.
      var words = s.partial !== "" ? s.partial : text
      var room2 = root.barBudget - s.hint.length - 1
      return root.elide(words, Math.max(room2, 8)) + " " + s.hint
    }
    if (text === "") text = root.phaseName()
    return text
  }

  // The text helpers (elide, neutralize) and the parser itself live in
  // StatusSource.qml, shared with the highlight service; the widget keeps
  // thin wrappers so its bindings read the same as before.
  function elide(value, limit) {
    return source.elide(value, limit)
  }

  function neutralize(value) {
    return source.neutralize(value)
  }

  property bool popupOpen: false
  function close() { popupOpen = false }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    // Glyph plus label, elided to the bar budget so the bar stays a bar; the
    // pair is markup-neutralized because the button owns the label's format.
    text: root.neutralize(root.glyph + " " + root.elide(root.barText(), root.barBudget))
    active: root.phase === "confirming"
    dimmed: root.phase === "stopped"
    tooltipText: root.tooltipText()
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.LeftButton) root.popupOpen = !root.popupOpen
    }
  }

  // The action line is the one piece of status that does not fit beside the
  // task in the bar, so thinking and acting carry it in the tooltip; with no
  // action yet, the full task stands in for the elided one.
  function tooltipText() {
    if (root.phase !== "thinking" && root.phase !== "acting") return ""
    var s = root.status
    if (s.action !== "") return strings.t("tooltip.action").arg(root.neutralize(s.action))
    if (s.task !== "") return root.neutralize(s.task)
    return ""
  }

  function resultText() {
    switch (root.status.result) {
      case "done": return strings.t("result.done")
      case "failed": return strings.t("result.failed")
      case "stopped": return strings.t("result.stopped")
      case "unverified": return strings.t("result.unverified")
      default: return root.status.result
    }
  }

  function popupRows() {
    var s = root.status
    return [
      { label: strings.t("popup.task"), value: s.task },
      { label: strings.t("popup.action"), value: s.action },
      { label: strings.t("popup.say"), value: s.say },
      { label: strings.t("popup.prompt"), value: s.prompt },
      { label: strings.t("popup.hint"), value: s.hint },
      { label: strings.t("popup.result"), value: root.resultText() },
      { label: strings.t("popup.lang"), value: s.lang }
    ]
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(340))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      anchors.fill: parent
      spacing: Style.space(6)

      Row {
        spacing: Style.space(8)

        Text {
          textFormat: Text.PlainText
          text: root.glyph
          color: Commons.Color.popups.text
          font.family: Style.font.family
          font.pixelSize: Style.font.iconLarge
          anchors.verticalCenter: parent.verticalCenter
        }

        Text {
          textFormat: Text.PlainText
          text: root.phaseName()
          color: Commons.Color.popups.text
          font.family: Style.font.family
          font.pixelSize: Style.font.subtitle
          font.bold: true
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      PanelSeparator {
        foreground: Commons.Color.popups.text
      }

      Repeater {
        model: root.popupRows()

        Column {
          required property var modelData
          width: column.width
          spacing: Style.space(1)
          visible: modelData.value !== ""

          Text {
            textFormat: Text.PlainText
            text: modelData.label
            color: Qt.darker(Commons.Color.popups.text, 1.4)
            font.family: Style.font.family
            font.pixelSize: Style.font.caption
          }

          Text {
            textFormat: Text.PlainText
            text: modelData.value
            color: Commons.Color.popups.text
            font.family: Style.font.family
            font.pixelSize: Style.font.body
            wrapMode: Text.Wrap
            width: parent.width
          }
        }
      }
    }
  }
}
