"""Chapter content for PROJECT_MANUAL.pdf.

`build_content(g)` receives the renderer's globals so it can use the shared
helpers (P, B, N, gap, codeblock, datatable, callout, PageBreak, styles) and
append directly to the module-level `story` list.
"""
from reportlab.lib import colors
from reportlab.platypus import PageBreak

INK = colors.HexColor("#1f2d3d")
ACCENT = colors.HexColor("#b00020")
BLUE = colors.HexColor("#1f6feb")
GREEN = colors.HexColor("#1a7f37")
GREY = colors.HexColor("#5a6673")
BOXBG = colors.HexColor("#eef4fc")
REDBG = colors.HexColor("#fdf0f0")


def build_content(g):
    P = g["P"]; B = g["B"]; N = g["N"]; gap = g["gap"]
    codeblock = g["codeblock"]; datatable = g["datatable"]
    callout = g["callout"]
    title = g["title"]; subtitle = g["subtitle"]
    h1 = g["h1"]; h2 = g["h2"]
    S = g["S"]

    # ---------------------------------------------------------------- cover
    gap(64)
    P("Air Quality Edge AI", title)
    P("ESP32-C3 three-class classifier &mdash; project manual, results "
      "and operations guide", subtitle)
    gap(14)
    rule = g["Table"]([[""]], colWidths=[110 * g["mm"]], rowHeights=[1.4])
    rule.setStyle(g["TableStyle"](
        [("BACKGROUND", (0, 0), (-1, -1), ACCENT)]))
    g["story"].append(rule)
    gap(16)
    P("Final state: 2026-11-29",
      S("c1", fontName="Helvetica-Bold", fontSize=11, leading=15,
        textColor=INK, alignment=1))
    gap(9)
    for line in [
        "22 recordings &middot; 41,398 sensor rows &middot; 15 channels "
        "&middot; 50-sample windows",
        "Two-stage classifier: 1D-CNN (good / not-good) + n03 threshold "
        "(moderate / poor)",
        "Stage 1: 100.00% held-out accuracy over 4 folds &middot; int8 "
        "model 5,120 bytes",
        "Composed pipeline verified 94/94 against PyTorch &middot; "
        "deployed and running on hardware",
    ]:
        P(line, S("c2", fontName="Helvetica", fontSize=9.4, leading=13.8,
                  textColor=GREY, alignment=1))
    gap(30)
    P("This document is the single reference for the project: what was "
      "planned, what was built, what was measured, what failed and why, "
      "how to run the pipeline end to end from WSL, and what every file "
      "in the repository is for.",
      S("c3", fontName="Helvetica-Oblique", fontSize=9.0, leading=13.4,
        textColor=GREY, alignment=1, leftIndent=28 * g["mm"],
        rightIndent=28 * g["mm"]))
    g["story"].append(PageBreak())

    # ------------------------------------------------------------ 0. usage
    P("0. How to use this manual", h1)
    P("The manual has three audiences. Each can stop reading once they "
      "have what they need.")
    gap(3)
    datatable([
        ["If you want to...", "Read"],
        ["Understand what was planned and whether it succeeded",
         "Sections 1, 2, 6"],
        ["Know why it was hard and what went wrong", "Section 5"],
        ["Rebuild or re-run the whole pipeline", "Sections 7, 8"],
        ["Add new recordings and get them into the model", "Section 9"],
        ["Find out what a particular file does", "Section 10"],
        ["Record new data, or test the sensor hardware",
         "Section 9.1 and 10.2"],
    ], [112 * g["mm"], 56 * g["mm"]])
    callout(
        "The one-paragraph summary",
        "The project classifies air quality as GOOD / MODERATE / POOR on an "
        "ESP32-C3 microcontroller, from a PMS5003 particle sensor, a DHT22 "
        "temperature/humidity sensor and an MQ-135 gas sensor. Everything "
        "runs on the device; there is no server. A single three-class "
        "network was tried first and did not work &mdash; it collapsed onto "
        "one class because moderate air was both scarce and numerically "
        "close to good air. The fix was a two-stage design: a small CNN "
        "that only decides <i>good versus not-good</i>, followed by a fixed "
        "numeric threshold on the raw particle count for <i>moderate versus "
        "poor</i>. That put the hard decision where a network is needed and "
        "the easy one where a comparison is unbeatable. The result is 100% "
        "stage-1 accuracy on held-out data, with the composed pipeline "
        "agreeing with PyTorch on all 94 held-out windows, deployed and "
        "running on the board.",
        colour=GREEN, bg=colors.HexColor("#eefaf0"))
    g["story"].append(PageBreak())

    # ------------------------------------------------------ 1. original plan
    P("1. The original plan", h1)
    P("The agreed scope was a complete, self-contained embedded machine-"
      "learning product &mdash; not a notebook experiment. Six stages, in "
      "this order:")
    gap(3)
    datatable([
        ["#", "Stage", "What it means"],
        ["1", "Preprocess",
         "Load recorded CSVs, clean them, cut into fixed windows, split by "
         "recording."],
        ["2", "Train", "Fit a model on the training windows."],
        ["3", "Export", "Serialize the model into a form with no Python "
         "dependency."],
        ["4", "Quantize", "Convert float weights to int8 so the model fits a "
         "microcontroller."],
        ["5", "Flash", "Embed the int8 model in firmware and write it to the "
         "ESP32-C3."],
        ["6", "Test", "Prove the firmware makes the same decision the "
         "training code would."],
    ], [9 * g["mm"], 24 * g["mm"], 135 * g["mm"]])
    P("Two constraints shaped everything that followed.")
    B("<b>It has to run on the device.</b> The ESP32-C3 has 320 KB of RAM "
      "and no operating system. A model needing Python, NumPy or dynamic "
      "allocation is not deployable. This is why stage 4 exists and why the "
      "final network is tiny.")
    B("<b>It has to be honest.</b> A model scoring 99% in a notebook but "
      "failing on the bench is worthless. Every number here was measured in "
      "a way that could fail, and the failures are recorded alongside the "
      "successes.")
    gap(4)
    P("Classes were defined by measured particle counts, not guesswork. "
      "The table below is the reference used throughout; <i>n03</i> is the "
      "count of 0.3-micron particles, the most responsive channel.")
    gap(3)
    datatable([
        ["Class", "n03 range (measured)", "Typical recordings"],
        ["GOOD", "177 &ndash; 411", "good_1 &hellip; good_7, clean indoor air"],
        ["MODERATE", "583 &ndash; 3,900",
         "moderate_1 &hellip; moderate_10, dust / cooking / traffic"],
        ["POOR", "5,797 &ndash; 17,380", "poor_1 &hellip; poor_5, smoke"],
    ], [26 * g["mm"], 42 * g["mm"], 100 * g["mm"]])
    N("These ranges overlap at the edges on purpose. That overlap is the "
      "central difficulty of the project and is the subject of section 5.")
    g["story"].append(PageBreak())

    # ------------------------------------------------------ 2. what was built
    P("2. What was actually built", h1)
    P("2.1 The two-stage architecture", h2)
    P("This is the decision path, and the single most important diagram in "
      "the document.")
    codeblock(
        """
                     sensor window: 15 channels x 50 samples
                                   |
                                   v
                    +------------------------------+
                    |  STAGE 1:  1D-CNN            |
                    |  1,346 parameters            |
                    |  int8, 5,120 bytes           |
                    |  output: P(good)             |
                    +------------------------------+
                                   |
                 +-----------------+-----------------+
                 |                                   |
        P(good) >= 0.50                     P(good) < 0.50
                 |                                   |
                 v                                   v
              GOOD                     median(raw n03) over the window
                                                     |
                                        +------------+------------+
                                        |                         |
                                   < 4,537                    >= 4,537
                                        |                         |
                                        v                         v
                                    MODERATE                     POOR
""",
        "The two-stage decision path. Stage 1 is learned; stage 2 is a "
        "fixed constant.")
    P("Why the split falls where it does matters more than the split. The "
      "measurable facts that forced it:")
    B("<b>GOOD versus NOT-GOOD is separable</b> in the raw data by a wide "
      "margin. There is a large gap in n03 between clean air and everything "
      "else.")
    B("<b>MODERATE versus POOR is separable by a constant</b>, once the cut "
      "point is known. Real poor air starts near 4,537 n03; moderate tops "
      "out far below. This is a magnitude comparison, and no network beats "
      "an <font face='Courier'>if</font> statement at a magnitude "
      "comparison.")
    B("<b>What is <i>not</i> separable</b> is moderate air just above the "
      "good range. A three-class network must place a boundary there from "
      "very few examples, and that is exactly where it failed.")
    P("So the network was given only the decision it can make, and the "
      "arithmetic decision was given to arithmetic.")

    P("2.2 The network", h2)
    datatable([
        ["Property", "Value"],
        ["Architecture",
         "Two 1D convolution blocks (kernel 5) &rarr; global average pool "
         "&rarr; linear"],
        ["Input", "15 channels &times; 50 timesteps (float32 training, "
         "int8 on device)"],
        ["Parameters", "1,346"],
        ["Output", "2 logits: <font face='Courier'>[not_good, good]</font>"],
        ["float32 model", "12,168 bytes"],
        ["int8 model", "5,120 bytes"],
        ["Flash used (whole firmware)", "999,580 bytes (31.8% of 3 MB)"],
        ["RAM used (whole firmware)", "52,460 bytes (16.0% of 320 KB)"],
    ], [52 * g["mm"], 116 * g["mm"]])

    P("2.3 The fifteen input channels", h2)
    P("Channel order is fixed and the firmware indexes by position, so the "
      "order must be identical in training, in the exported model and in "
      "the generated C header. <b>Channel 6 is n03</b> and the stage-2 "
      "threshold reads it, which makes that index load-bearing.")
    codeblock(
        """
 0  pm1_cf1      5  pm10_atm    10  n50        -------
 1  pm25_cf1     6  n03   <---  11  n100       channel 6 feeds
 2  pm10_cf1     7  n05         12  mq135_raw    the stage-2 threshold
 3  pm1_atm      8  n10         13  temp_c
 4  pm25_atm     9  n25         14  hum_pct
""")
    P("This index is not cosmetic. A column-order change breaks stage 2 "
      "silently while leaving stage 1 working, producing a classifier that "
      "is right about good/not-good and wrong about moderate/poor &mdash; a "
      "confusing failure. The verification script checks it explicitly.")
    g["story"].append(PageBreak())

    # ------------------------------------------------------------- 3. data
    P("3. The dataset", h1)
    P("22 recordings, 41,398 rows at roughly 2-second sampling, giving "
      "about 1,000 usable training windows.")
    datatable([
        ["Class", "Files", "Rows", "Notes"],
        ["GOOD", "7", "14,732", "Two clusters &mdash; see section 5.3"],
        ["MODERATE", "10", "13,619",
         "Includes 4 re-recordings made for the ambiguous band"],
        ["POOR", "5", "11,047", "Smoke; one file opens with a cold sensor"],
        ["Total", "22", "41,398", ""],
    ], [24 * g["mm"], 15 * g["mm"], 21 * g["mm"], 108 * g["mm"]])
    P("The most important recordings are the four made specifically to fill "
      "the ambiguous band between good and moderate. Before them only 31 "
      "windows existed across the entire dataset in the 450&ndash;750 n03 "
      "range &mdash; and every error the model made lived there. After "
      "recording moderate_7 through moderate_10, that count reached 101.")
    datatable([
        ["Recording", "Windows", "In band 450&ndash;800", "Role"],
        ["moderate_6", "11", "2", "Valid but mostly above the band"],
        ["moderate_7", "15", "15",
         "The single most useful file &mdash; continuous 574&ndash;795"],
        ["moderate_8", "17", "17", "Includes windows down to 463"],
        ["moderate_9", "18", "17", "Includes windows down to 456"],
        ["moderate_10", "22", "21", "Largest single contribution"],
    ], [28 * g["mm"], 20 * g["mm"], 42 * g["mm"], 78 * g["mm"]])
    callout(
        "Why this mattered so much",
        "The model's only failure mode was calling soft-moderate air GOOD. "
        "It did so because it had almost no examples in that range and "
        "because the ranges genuinely overlap. Adding more poor air, or more "
        "very-clean good air, would not have helped at all. Only recordings "
        "<i>inside</i> the overlap help &mdash; which is why the campaign "
        "targeted that band and stopped once it passed 100 windows.",
        colour=BLUE, bg=BOXBG)
    g["story"].append(PageBreak())

    # ---------------------------------------------------------- 4. results
    P("4. Results", h1)
    P("4.1 The headline number", h2)
    P("Stage-1 accuracy on held-out recordings, using a leave-one-file-out "
      "protocol that holds out one file per class per fold and rotates "
      "which files serve as the final test set.")
    datatable([
        ["Fold", "Held out for validation", "Val good / not-good",
         "Accuracy", "Best epoch"],
        ["1", "good_7, moderate_10, poor_1", "33 / 64", "100.00%", "102"],
        ["2", "good_6, moderate_1, poor_2", "35 / 89", "100.00%", "104"],
        ["3", "good_5, moderate_2, poor_3", "30 / 90", "100.00%", "120"],
        ["4", "good_4, moderate_3, poor_4", "38 / 89", "100.00%", "116"],
    ], [11 * g["mm"], 62 * g["mm"], 33 * g["mm"], 31 * g["mm"],
        31 * g["mm"]])
    P("Mean <b>100.00%</b>, standard deviation <b>0.00</b>, zero folds with "
      "good-recall collapse.")

    P("4.2 Why this 100% is trustworthy (an earlier one was not)", h2)
    P("A perfect score is a red flag, not a result. Earlier in the project a "
      "different protocol also produced 100% with zero variance, and it was "
      "<b>false</b>: the folds turned out to be testing almost the same "
      "files. Only five distinct test files existed across four folds, and "
      "the good/not-good gap in those windows was about 300 units &mdash; "
      "one easy test set scored four times.")
    P("The current protocol was audited against exactly that failure and "
      "passes:")
    datatable([
        ["Check", "Result"],
        ["Distinct test files across all folds", "12 (previously 5)"],
        ["Times each test file is used", "Exactly once"],
        ["Overlap between a fold's test and validation sets", "None"],
        ["Folds with collapsed good-recall", "0 of 4"],
        ["In-band (450&ndash;800 n03) windows scored",
         "82, of which 0 wrong"],
    ], [92 * g["mm"], 76 * g["mm"]])
    P("The in-band figure is the important one. The model is not passing "
      "because the test set avoided the difficult region &mdash; 82 scored "
      "windows sit exactly where it used to fail, and it gets all of them "
      "right. At nearly identical particle counts it separates them using "
      "the other fourteen channels:")
    codeblock(
        """
   n03      true        predicted   verdict
   455      good        good        ok
   456      not_good    not_good    ok
   458      good        good        ok
   460      good        good        ok
   460      not_good    not_good    ok
""",
        "Same n03, opposite labels, both correct. A threshold alone cannot "
        "produce this.")

    P("4.3 The composed pipeline", h2)
    P("Stage-1 accuracy is not the product. The product is the full "
      "two-stage decision, verified separately because stage 2 introduces "
      "its own boundary.")
    datatable([
        ["Check", "Result"],
        ["Stage-1 held-out accuracy", "100.00% (94/94)"],
        ["Composed 3-class accuracy", "98.94% (93/94)"],
        ["Firmware vs PyTorch decision agreement", "1.0000 (94/94)"],
        ["Maximum |P(good) firmware &minus; PyTorch|", "0.0275"],
    ], [104 * g["mm"], 64 * g["mm"]])
    callout(
        "Read the 98.94% honestly",
        "One window in ninety-four is routed to the wrong class by the "
        "<i>threshold</i>, not by the network. Stage 1 is perfect on that "
        "set; the composed pipeline is not. This is the correct way to "
        "report it &mdash; quoting 100% would hide a real stage-2 boundary "
        "effect that a future change could widen. The 94/94 decision "
        "agreement is a separate and strong statement: for every window, "
        "firmware and Python chose identically.")
    P("4.4 The progression", h2)
    datatable([
        ["Stage of the work", "Result"],
        ["Original single 3-class CNN",
         "79.23% &mdash; collapsed onto one class"],
        ["Two-stage redesign, first measurement",
         "89.94% &mdash; but 2 of 7 folds at 66.67%"],
        ["CV protocol repaired (third attempt)", "97.20% &plusmn; 4.40"],
        ["New band data added, final model",
         "100.00% stage-1, 98.94% composed"],
    ], [82 * g["mm"], 86 * g["mm"]])
    g["story"].append(PageBreak())

    # ------------------------------------------------------- 5. challenges
    P("5. The challenges, and what they cost", h1)
    P("The failures were more instructive than the successes, and most will "
      "recur if their causes are forgotten.")

    P("5.1 The model collapsed onto one class", h2)
    P("<b>Symptom.</b> Every reading, good or bad, was classified MODERATE. "
      "The serial log showed <font face='Courier'>conf=83% probs=11/83/6"
      "</font> on essentially every sample &mdash; an 83%-confident, "
      "unchanging answer.")
    P("<b>Cause.</b> Three classes, but moderate air was under-represented "
      "and adjacent to good. The network minimised loss by always "
      "predicting the middle class. This is not trainable away with more "
      "epochs; the data lacks the signal for a boundary there.")
    P("<b>Fix.</b> Split the problem. The network decides only "
      "good/not-good, where separation is large; a constant handles "
      "moderate/poor, where separation is arithmetic.")

    P("5.2 Validation sets that could not see the failure", h2)
    P("<b>Symptom.</b> The early-stopping metric looked stable and "
      "unremarkable, yet the model failed in the field.")
    P("<b>Cause.</b> Each fold held out a single <i>good</i> file, so every "
      "validation set was 100% good and the metric never saw a not-good "
      "window. Early stopping optimised half the problem blind. The tell "
      "was a validation loss frozen at exactly the same value while "
      "training loss kept falling.")
    P("<b>Fix.</b> Hold out one file <i>per class</i> in every fold, and "
      "re-score each fold from its own saved checkpoint instead of trusting "
      "the stored summary.")

    P("5.3 A genuine hazard: good air is bimodal", h2)
    P("<b>Symptom.</b> The first balanced-fold attempt made things "
      "<i>worse</i> &mdash; mean accuracy fell to 85.13% and one fold had "
      "good-recall of exactly 0.00.")
    P("<b>Cause.</b> The seven good recordings are not one population. "
      "Three sit near n03 165&ndash;236; four near 325&ndash;411. Those are "
      "two clean-air conditions, not noise. Holding out a low-cluster file "
      "left the model training on a good class drawn almost entirely from "
      "the high cluster, and it refused to call anything good.")
    P("<b>Fix.</b> Mode-safe folds: hold out good files only from the high "
      "cluster, so all three low-cluster files always stay in training. The "
      "clusters are derived at runtime by sorting recordings by median n03 "
      "and cutting at the largest gap &mdash; not hard-coded.")

    P("5.4 A perfect score that was not real", h2)
    P("<b>Symptom.</b> 100.00% on all four folds, standard deviation 0.00.")
    P("<b>Cause.</b> The per-fold test candidate list was small and not "
      "rotated, so the same two or three files were used as the test set "
      "every fold. Four folds measured one easy test set four times.")
    P("<b>Fix.</b> Rotate the test draw by fold index. Distinct test files "
      "went from 5 to 12, each used exactly once. This is the protocol "
      "behind the 100% in section 4.")

    P("5.5 The harness was wrong more than once", h2)
    P("Two separate &ldquo;model bugs&rdquo; were in fact bugs in the "
      "measuring code, and both produced confident, wrong conclusions.")
    B("A confidence-analysis script passed a filename where the split "
      "function expected a <i>validation</i> set, so the windows under test "
      "were excluded from training and the script reported the model was "
      "near-certain about poor air. It was scoring a degenerate setup.")
    B("A recording-check script ran a stale copy of itself and reported "
      "that a file had no corrupt rows, when the data had contained one all "
      "along. The check was broken, not the data.")
    callout(
        "The rule this produced",
        "When a result is surprising, verify the harness before concluding "
        "anything about the model. In both cases the honest answer was "
        "&ldquo;my measurement is broken&rdquo;, and in both cases the "
        "first instinct was to blame the network.")

    P("5.6 Deployment traps", h2)
    datatable([
        ["Problem", "Effect", "Resolution"],
        ["Firmware used a stale threshold",
         "Model said MODERATE, device said POOR",
         "Constant generated from the same JSON the model is exported from"],
        ["Float literal emitted as <font face='Courier'>4537f</font>",
         "C++ error: no numeric literal operator",
         "Always emit a decimal point"],
        ["Ternaries nested too deeply in C++", "Compile error",
         "Rewritten as explicit if/else"],
        ["No composed 3-class metric existed",
         "&ldquo;How often POOR when MODERATE?&rdquo; unanswerable",
         "Stage-2 accuracy now reported separately (4.3)"],
    ], [48 * g["mm"], 52 * g["mm"], 68 * g["mm"]])
    g["story"].append(PageBreak())

    # ---------------------------------------------------- 6. what succeeded
    P("6. What was achieved", h1)
    P("Against the six original scope stages:")
    datatable([
        ["#", "Stage", "Status", "Evidence"],
        ["1", "Preprocess", "Done",
         "22 recordings cleaned, windowed, split by file"],
        ["2", "Train", "Done", "4-fold CV, 100% held-out stage-1 accuracy"],
        ["3", "Export", "Done", "float32 TFLite, 12,168 bytes"],
        ["4", "Quantize", "Done",
         "int8 TFLite, 5,120 bytes, accuracy preserved"],
        ["5", "Flash", "Done",
         "Embedded in firmware, 31.8% flash, 16.0% RAM"],
        ["6", "Test", "Done",
         "94/94 agreement with PyTorch; running on hardware"],
    ], [9 * g["mm"], 24 * g["mm"], 16 * g["mm"], 119 * g["mm"]])
    P("Beyond the original scope the work also produced a defensible "
      "evaluation protocol, a firmware-consistency verifier that "
      "re-implements the C++ decision path in Python from the generated "
      "header rather than from the JSON, and automated tests covering the "
      "fold-construction rules.")
    P("What is <i>not</i> claimed: this is 22 recordings from one "
      "environment. It is not a general-purpose air-quality instrument. The "
      "numbers describe how well the model learned this data, not how it "
      "would perform in an unvisited room.")
    g["story"].append(PageBreak())

    # ------------------------------------------------- 7. WSL command ref
    P("7. Complete command reference (WSL)", h1)
    P("Every command below is copy-paste ready for WSL bash. Run them from "
      "the repository root unless a step says otherwise.")
    callout(
        "Paths and interpreter",
        "Repository root: <font face='Courier'>/mnt/f/All_AboutProject/"
        "air-quality-edge-ai</font><br/>"
        "Python: <font face='Courier'>venv_py312/bin/python</font> "
        "(3.12, inside the repo)<br/>"
        "Windows drive F: appears in WSL as <font face='Courier'>/mnt/f"
        "</font>.<br/>"
        "Every command below calls the interpreter by explicit path. Do not "
        "activate a venv in one shell and use another &mdash; explicit "
        "paths remove that class of mistake.",
        colour=BLUE, bg=BOXBG)

    P("7.0 The six stages, and which file does each", h2)
    P("If you remember the project as <b>preprocess &rarr; train &rarr; "
      "export &rarr; quantize &rarr; flash &rarr; test</b>, this table is "
      "the map from that mental model to actual commands. Two entries are "
      "not separate scripts: <b>preprocess</b> is a library called "
      "<i>inside</i> training, and <b>export/quantize</b> are two halves of "
      "one script.")
    datatable([
        ["Stage", "What happens", "Where it lives", "Section"],
        ["<b>Preprocess</b>",
         "Sentinel &minus;999 &rarr; NaN, per-recording median fill, cut "
         "each recording into 50-row windows, pick the 15 channels in fixed "
         "order, record which file each window came from",
         "<font face='Courier'>ml/src/preprocess.py</font><br/>"
         "<i>(called automatically &mdash; no command of its own)</i>",
         "7.2, 10.4"],
        ["<b>Train</b>",
         "4-fold cross-validation, early stopping, write one checkpoint per "
         "fold",
         "<font face='Courier'>ml/src/training/stage1_cv.py</font>",
         "7.3"],
        ["<b>Export</b>",
         "PyTorch weights &rarr; TensorFlow Lite <i>float32</i>",
         "<font face='Courier'>ml/src/training/export_stage1.py</font><br/>"
         "<i>(first half of the same run)</i>",
         "7.4"],
        ["<b>Quantize</b>",
         "float32 &rarr; <i>int8</i>, 12,168 &rarr; 5,120 bytes, then emit "
         "the two C headers",
         "<font face='Courier'>export_stage1.py</font> +<br/>"
         "<font face='Courier'>generate_norm_params.py</font> +<br/>"
         "<font face='Courier'>generate_model_header.py</font>",
         "7.4, 7.5"],
        ["<b>Flash</b>",
         "Compile firmware with the int8 model baked in, write to the board",
         "<font face='Courier'>firmware/</font> via PlatformIO",
         "7.7"],
        ["<b>Test</b>",
         "On the host: re-implement the C++ decision in Python and compare "
         "with PyTorch. On the board: read the serial verdicts",
         "<font face='Courier'>ml/scripts/verify_firmware_logic.py</font><br/>"
         "<font face='Courier'>tools/serial_sniff.py</font>",
         "7.6, 7.8"],
    ], [24 * g["mm"], 58 * g["mm"], 62 * g["mm"], 24 * g["mm"]])
    callout(
        "The two things that most often cause confusion",
        "<b>1. There is no &ldquo;preprocess&rdquo; command.</b> "
        "<font face='Courier'>preprocess.py</font> is a library. It runs "
        "automatically every time you train or verify. You never invoke it "
        "directly, and you never need to. If you want to <i>see</i> what it "
        "produced, use <font face='Courier'>preview_data.py</font> or "
        "<font face='Courier'>check_recording.py</font>.<br/><br/>"
        "<b>2. Export and quantize are one command.</b> "
        "<font face='Courier'>export_stage1.py</font> writes float32 "
        "<i>and</i> int8 in a single run. There is no separate "
        "&ldquo;quantize&rdquo; step to remember &mdash; it is the second "
        "half of §7.4.",
        colour=GREEN, bg=colors.HexColor("#eefaf0"))
    P("One further file to be aware of: <font face='Courier'>ml/"
      "run_pipeline.py</font> is an older sklearn/RandomForest entry point "
      "from before the two-stage design. <b>It is not part of this "
      "pipeline.</b> Training happens in <font face='Courier'>stage1_cv.py"
      "</font>. If you see <font face='Courier'>run_pipeline.py</font> "
      "anywhere, ignore it.")

    P("7.1 Enter the environment", h2)
    codeblock("""
cd /mnt/f/All_AboutProject/air-quality-edge-ai
source venv_py312/bin/activate        # optional
python -V                             # expect Python 3.12.x
""")

    P("7.2 PREPROCESS check &mdash; validate data before anything else", h2)
    P("This is the stage that <font face='Courier'>preprocess.py</font> "
      "will later act on. Running it first is what stops a corrupt or "
      "truncated recording from silently poisoning training. Read-only, and "
      "safe to run on a file that is still being written.")
    codeblock("""
# Per-file QC: rows, duration, n03 percentiles, windows in the target
# band, corrupt-row sentinels, duplicates.
venv_py312/bin/python ml/scripts/check_recording.py \\
    data/raw/moderate/moderate_10_20261129_125806.csv

# Whole-dataset view: how many training windows exist in the ambiguous
# band, and which files supply them.
venv_py312/bin/python ml/scripts/band_coverage.py
""",
        "Accept a new file only if the '< 450' count is 0 and most windows "
        "land in 450-800.")

    P("7.3 TRAIN &mdash; cross-validation", h2)
    P("This runs <b>preprocess</b> internally (clean &rarr; window &rarr; "
      "15 channels) and then trains the 2-class CNN. You do not run "
      "preprocess as a separate command.")
    codeblock("""
export PYTHONPATH=.
venv_py312/bin/python -m ml.src.training.stage1_cv \\
    --mode-safe-folds --rotate-test \\
    --output ml/artifacts/stage1_cv_newdata.pt
""",
        "Both flags matter. --mode-safe-folds prevents good-recall "
        "collapse; --rotate-test prevents four folds measuring one test "
        "set. See 5.3 and 5.4.")
    P("Expected output ends with a summary table and <font face='Courier'>"
      "wrote ml/artifacts/stage1_cv_newdata_metrics.json</font>. Each fold "
      "also writes a checkpoint named after the files it held out.")

    P("7.4 EXPORT + QUANTIZE &mdash; one command, two outputs", h2)
    P("This single run writes the float32 model <i>and</i> the int8 model. "
      "There is no separate quantize step.")
    codeblock("""
export PYTHONPATH=.
venv_py312/bin/python -m ml.src.training.export_stage1 \\
    --checkpoint "ml/artifacts/stage1_cv_good_7+moderate_10+poor_1_wd3.pt" \\
    --output-dir ml/artifacts \\
    --test-shift 0
""",
        "--test-shift is the 0-based fold index, used to rebuild the same "
        "test split for the accuracy gate.")
    P("This produces <font face='Courier'>ml/artifacts/tflite/"
      "stage1_cnn_float32.tflite</font>, <font face='Courier'>stage1_cnn_"
      "int8.tflite</font> and <font face='Courier'>stage1_model_params.json"
      "</font>. Expect roughly: float32 12 KB, int8 5 KB, int8 test "
      "accuracy equal to PyTorch.")

    P("7.5 QUANTIZE (part 2) &mdash; regenerate the firmware headers", h2)
    P("The int8 model exists after 7.4, but the firmware cannot see it yet. "
      "It needs two generated C headers. Both must be regenerated whenever "
      "the model changes; skipping either produces a device that runs the "
      "old model.")
    codeblock("""
export PYTHONPATH=.

# Normalisation constants + the stage-2 n03 threshold
venv_py312/bin/python -m ml.src.training.generate_norm_params \\
    --params ml/artifacts/tflite/stage1_model_params.json \\
    --out firmware/include/aq_norm_params.h

# The int8 model itself, as a C array
venv_py312/bin/python -m ml.src.training.generate_model_header \\
    --tflite ml/artifacts/tflite/stage1_cnn_int8.tflite \\
    --out firmware/include/aq_model_data.h \\
    --name g_air_quality_model
""")

    P("7.6 TEST (part 1) &mdash; verify firmware logic on the host", h2)
    P("Do this before flashing. It re-implements the C++ decision path in "
      "Python using the generated header's constants, with int8 round "
      "trips, and compares against PyTorch. This catches a broken header or "
      "a mismatched threshold before anything reaches the board.")
    codeblock("""
export PYTHONPATH=.
venv_py312/bin/python ml/scripts/verify_firmware_logic.py \\
    --checkpoint "ml/artifacts/stage1_cv_good_7+moderate_10+poor_1_wd3.pt" \\
    --header firmware/include/aq_norm_params.h \\
    --test-shift 0
""",
        "Pass condition: 'decision agreement : 1.0000' and 'RESULT: PASS'.")

    P("7.7 FLASH &mdash; build and upload", h2)
    P("PlatformIO is not on the PATH. Use the full path to <font "
      "face='Courier'>pio.exe</font> from PowerShell, not from WSL.")
    codeblock("""
# PowerShell (Windows side) - not WSL
cd F:\\All_AboutProject\\air-quality-edge-ai\\firmware

& "$env:USERPROFILE\\.platformio\\penv\\Scripts\\pio.exe" run
& "$env:USERPROFILE\\.platformio\\penv\\Scripts\\pio.exe" run -t upload \\
    --upload-port COM3
""",
        "Upload speed is pinned to 115200 in platformio.ini; the C3 USB-CDC "
        "port drops 460800.")

    P("7.8 TEST (part 2) &mdash; read the verdicts off the board", h2)
    P("<font face='Courier'>pio device monitor</font> needs an interactive "
      "terminal and fails when piped. A helper that releases the port "
      "cleanly on exit ships with the repo:")
    codeblock("""
# PowerShell, from the repository root
python tools/serial_sniff.py COM3 30
""",
        "Args are port and seconds. It releases the COM port on exit so a "
        "following upload is not blocked.")
    P("Look for lines like this once the window is full (50 samples):")
    codeblock("""
# ML GOOD conf=99% probs=99/0/0 med_n03=252
""",
        "probs is [good, moderate, poor]. med_n03 is the stage-2 input: "
        "below 4537 means MODERATE rather than POOR.")
    N("A new window needs about 100 seconds of samples before the first "
      "# ML line appears. Silence for the first two minutes is normal.")

    P("7.9 Running the automated tests", h2)
    codeblock("""
export PYTHONPATH=.
venv_py312/bin/python -m pytest ml/tests -q
""",
        "Expect '7 passed'. The suite checks fold construction (no split "
        "overlap, low-cluster retention, test diversity) and that the "
        "generated C float literals are valid C++.")
    g["story"].append(PageBreak())

    # ------------------------------------------- 8. adding a new recording
    P("8. Adding a new recording to the model", h1)
    P("This is the most likely future task. It is not simply &ldquo;drop the "
      "CSV in and retrain&rdquo; &mdash; four things go wrong repeatedly, "
      "and each is checkable in advance.")

    P("8.1 The five-step procedure", h2)
    datatable([
        ["#", "Do this", "Why"],
        ["1", "Save the CSV to <font face='Courier'>data/raw/&lt;class&gt;/"
         "</font> with a zero-padded name",
         "The file stem becomes the label. Folder name is the class."],
        ["2", "Run <font face='Courier'>check_recording.py</font> on it",
         "Rejects truncated, empty or corrupt files before they reach "
         "training."],
        ["3", "Run <font face='Courier'>band_coverage.py</font>",
         "Tells you whether the file actually adds anything where the model "
         "is weak."],
        ["4", "Re-run cross-validation (7.3)",
         "The new file becomes a validation fold automatically."],
        ["5", "Re-export, re-verify, re-flash (7.4-7.8)",
         "Headers, TFLite and firmware must all move together."],
    ], [9 * g["mm"], 74 * g["mm"], 85 * g["mm"]])

    P("8.2 What the file must satisfy", h2)
    datatable([
        ["Requirement", "How to check", "Consequence if violated"],
        ["Enough rows", "check_recording.py row count",
         "A file shorter than one window yields nothing"],
        ["No corrupt sentinels",
         "check_recording.py flags -999",
         "-999 enters normalisation as a real value and poisons the mean"],
        ["Correct label",
         "The n03 distribution must match the folder",
         "The single worst error: a mislabelled file teaches the model a "
         "false boundary"],
        ["In the region you care about", "band_coverage.py",
         "A file far from the weak region adds rows but no skill"],
    ], [40 * g["mm"], 54 * g["mm"], 74 * g["mm"]])

    callout(
        "The -999 sentinel",
        "A sensor read failure is written as <font face='Courier'>-999"
        "</font>, not as a blank. If one slips through, it is standardised "
        "as a legitimate outlier and shifts the per-channel mean used for "
        "normalisation &mdash; which degrades stage 2 silently, because "
        "stage 2 reads raw n03 and the median is computed on window values "
        "that may now contain the sentinel. Check every file.",
        colour=ACCENT, bg=REDBG)

    P("8.3 Do not change the class balance carelessly", h2)
    P("More data is not automatically better. The good class is bimodal "
      "(section 5.3) and folds are built by holding out one file per class. "
      "Adding several files of one class shifts which files are eligible to "
      "be held out and can silently break the balance guarantee. After any "
      "addition, confirm the run prints a validation split with both "
      "classes represented and that zero folds collapse.")

    P("8.4 When to stop collecting", h2)
    P("Collection is complete when the ambiguous band holds well over 100 "
      "windows and new files stop changing the in-band error count. Both "
      "held at the end of this project: 101 windows, and the in-band error "
      "count went to zero. Recording further <i>easy</i> data would not "
      "improve anything measurable.")
    g["story"].append(PageBreak())

    # ------------------------------------------ 9. recording new data
    P("9. Recording new data and testing the sensor", h1)
    P("The firmware has two alternative main files. Exactly one is active "
      "at a time, chosen by the file extension: PlatformIO compiles "
      "<font face='Courier'>.cpp</font> and ignores <font face='Courier'>"
      ".disabled</font>.")

    P("9.1 Switching between the three modes", h2)
    datatable([
        ["Mode", "Active file", "Use for"],
        ["Normal operation", "src/main.cpp",
         "Running the classifier and showing the result"],
        ["Data collection", "src/raw_data_collection.cpp",
         "Recording new training CSVs over serial"],
        ["Sensor test", "src/sensor_test.cpp",
         "Checking the PMS5003 / DHT22 / MQ-135 individually"],
    ], [36 * g["mm"], 56 * g["mm"], 76 * g["mm"]])
    P("To switch, rename so that the wanted file ends in <font "
      "face='Courier'>.cpp</font> and every other main file ends in <font "
      "face='Courier'>.cpp.disabled</font>:")
    codeblock("""
cd firmware/src

# Go to data-collection mode
mv main.cpp main.cpp.disabled
mv raw_data_collection.cpp.disabled raw_data_collection.cpp

# Go back to normal operation
mv raw_data_collection.cpp raw_data_collection.cpp.disabled
mv main.cpp.disabled main.cpp
""")
    callout(
        "Only one main() may be active",
        "Two active <font face='Courier'>.cpp</font> files that both define "
        "<font face='Courier'>setup()</font> and <font face='Courier'>loop()"
        "</font> fail to link with duplicate-symbol errors. The renaming "
        "trick is how exclusivity is enforced without a build system "
        "change.",
        colour=BLUE, bg=BOXBG)

    P("9.2 Recording a session", h2)
    codeblock("""
# 1. Switch to data-collection mode (see 9.1), then flash:
cd F:\\All_AboutProject\\air-quality-edge-ai\\firmware
& "$env:USERPROFILE\\.platformio\\penv\\Scripts\\pio.exe" run -t upload \\
    --upload-port COM3

# 2. Capture a few seconds to confirm it is streaming:
python tools/serial_sniff.py COM3 20

# 3. For a real session, redirect stdout to a file (PowerShell):
python tools/serial_sniff.py COM3 1200 > session.csv
""", "1200 seconds = 20 minutes. See 9.4 for how long to record.")

    P("9.3 What the recording looks like", h2)
    P("One comma-separated row per sample, roughly every 2 seconds, in the "
      "fixed channel order of section 2.3. Lines beginning with <font "
      "face='Courier'>#</font> are diagnostics and must be stripped.")

    P("9.4 How long, and when to stop", h2)
    P("Twenty minutes is enough. At 2-second sampling and 50-sample windows "
      "that yields about 22 windows per recording, which is why four "
      "recordings moved the band from 31 windows to 101.")
    callout(
        "Stop and restart rather than salvage",
        "If the air drifts out of the intended class mid-recording, stop "
        "and start a new file. A recording whose second half belongs to a "
        "different class is mislabelled data, and mislabelling is the one "
        "error that cannot be detected automatically &mdash; the model will "
        "happily learn the false boundary. Watch the live n03 reading and "
        "abandon the run early if it moves out of range.")

    P("9.5 What to record next, if anything", h2)
    P("Record <b>moderate at the soft end</b> (roughly 500&ndash;800 n03), "
      "not poor, and not more very-clean good air. If a future dataset "
      "expands, the only regions that can still improve the model are the "
      "overlap between good and moderate, and any environment genuinely "
      "different from the one sampled so far.")
    g["story"].append(PageBreak())

    # ------------------------------------------------- 10. file inventory
    P("10. What every file is for", h1)
    P("Every file that remains in the repository, grouped by purpose. If a "
      "file is not listed here it was removed during the final cleanup; "
      "removed material is preserved in <font face='Courier'>archive/"
      "</font>.")

    P("10.1 Firmware &mdash; active source", h2)
    datatable([
        ["File", "Role"],
        ["src/main.cpp",
         "Active entry point. Runs the classifier, prints the # ML line, "
         "drives the display."],
        ["src/aq_model.cpp / .h",
         "TFLite Micro interpreter and the two-stage decision. Contains "
         "<font face='Courier'>aq_model_predict()</font> and the stage-2 "
         "threshold comparison."],
        ["src/pms5003.cpp",
         "PMS5003 particle sensor driver. Produces the 12 particle "
         "channels."],
        ["src/sensors.cpp",
         "DHT22 temperature/humidity and MQ-135 gas sensor reads."],
        ["src/display.cpp / .h",
         "SSD1306 OLED rendering, including the status screen."],
        ["src/net.cpp / .h",
         "WiFi and HTTP upload. Not required for classification."],
        ["src/status_led.cpp / .h", "RGB status indication."],
        ["src/i2c_scan.cpp / .h",
         "Diagnostic: reports which devices respond on the I2C bus."],
    ], [46 * g["mm"], 122 * g["mm"]])

    P("10.2 Firmware &mdash; kept disabled on purpose", h2)
    datatable([
        ["File", "Keep it because"],
        ["src/raw_data_collection.cpp.disabled",
         "Records new training CSVs over serial. Needed every time more "
         "data is collected (section 9)."],
        ["src/sensor_test.cpp.disabled",
         "Exercises each sensor independently. Needed when wiring or a "
         "sensor is suspected faulty."],
    ], [62 * g["mm"], 106 * g["mm"]])
    N("Both end in .disabled so PlatformIO will not compile them. Rename "
      "to .cpp to activate &mdash; but only one main file may be active.")

    P("10.3 Firmware &mdash; generated headers", h2)
    datatable([
        ["File", "Generated by", "What it holds"],
        ["include/aq_model_data.h",
         "generate_model_header.py",
         "The int8 TFLite model as a C byte array"],
        ["include/aq_norm_params.h",
         "generate_norm_params.py",
         "Per-channel mean/std, int8 scales and zero points, "
         "<font face='Courier'>AQ_POOR_N03_THRESHOLD</font>"],
    ], [44 * g["mm"], 48 * g["mm"], 76 * g["mm"]])
    callout(
        "Never hand-edit the generated headers",
        "They are overwritten on every export, and any manual change is "
        "lost. If a constant is wrong, fix the thing that generates it. A "
        "hand-edited threshold is how the device and the model drifted "
        "apart earlier in the project (section 5.6).",
        colour=ACCENT, bg=REDBG)

    P("10.4 Machine-learning code", h2)
    datatable([
        ["File", "Role"],
        ["src/config.py", "PipelineConfig: window size, stride, split mode."],
        ["src/dataset.py",
         "Discovers and loads <font face='Courier'>data/raw/&lt;class&gt;/*"
         ".csv</font> and tags every row with its source file, which is "
         "what makes file-level (honest) splitting possible."],
        ["src/preprocess.py",
         "<b>The preprocess stage.</b> Turns the &minus;999 sentinel into "
         "NaN, fills gaps with each recording's own median, cuts recordings "
         "into 50-row windows, and fixes the 15-channel order. Called by "
         "training and verification &mdash; never run as its own command."],
        ["run_pipeline.py",
         "<b>Legacy, not part of this pipeline.</b> An older "
         "sklearn/RandomForest entry point from before the two-stage "
         "design. Kept only for reference."],
        ["training/stage1_cv.py",
         "<b>The training entry point.</b> Fold construction, early "
         "stopping, per-fold checkpoints. Contains the mode-safe and "
         "rotated-test logic."],
        ["training/stage1_train.py",
         "The training loop for one fold; writes the checkpoint."],
        ["training/export_stage1.py",
         "<b>The export entry point.</b> PyTorch &rarr; TFLite float32 "
         "&rarr; int8, with an accuracy gate."],
        ["training/model.py", "The CNN definition (AirQualityCNN1D)."],
        ["training/generate_norm_params.py",
         "Sidecar JSON &rarr; <font face='Courier'>aq_norm_params.h</font>."],
        ["training/generate_model_header.py",
         ".tflite &rarr; <font face='Courier'>aq_model_data.h</font>."],
        ["training/two_stage_data.py",
         "Builds the raw n03 series used by the stage-2 threshold."],
        ["training/inspect_tflite.py",
         "Prints an exported model's ops, shapes and quantisation."],
    ], [56 * g["mm"], 112 * g["mm"]])

    P("10.5 Analysis and verification tools", h2)
    datatable([
        ["File", "Why it is kept"],
        ["ml/scripts/verify_firmware_logic.py",
         "<b>Run before every flash.</b> Re-implements the C++ decision in "
         "Python and compares with PyTorch."],
        ["ml/scripts/check_recording.py",
         "Per-file QC. Section 7.2."],
        ["ml/scripts/band_coverage.py",
         "Counts training windows in the ambiguous band. Section 3."],
        ["tools/verify_newdata_cv.py",
         "Re-scores each fold's checkpoint independently of the stored "
         "metrics."],
        ["tools/serial_sniff.py",
         "Serial capture that releases the port cleanly. Section 7.8."],
        ["tools/prune_artifacts.sh",
         "Trims ml/artifacts to the documented set. Idempotent."],
    ], [56 * g["mm"], 112 * g["mm"]])
    N("The remaining ml/scripts/*.py files are one-off analyses that "
      "produced the numbers in section 5. They are retained as evidence and "
      "are not part of the routine pipeline.")
    g["story"].append(PageBreak())

    # -------------------------------------------------- 11. housekeeping
    P("11. Repository state, archiving and cleanup", h1)
    P("11.1 What was cleaned up, and what was preserved", h2)
    P("The repository had accumulated checkpoints, metric sidecars, "
      "duplicate scripts and stray experiments. The cleanup was measured, "
      "not estimated: <font face='Courier'>ml/artifacts/</font> held "
      "<b>137 files</b>, and <b>106 of them were removed</b>, leaving "
      "<b>31</b>. Every removed file was copied to <font "
      "face='Courier'>archive/</font> first, so nothing is unrecoverable.")
    datatable([
        ["Measure", "Count"],
        ["Files in ml/artifacts/ before cleanup", "137"],
        ["Files removed", "106"],
        ["Files retained", "31"],
        ["Model checkpoints (.pt) before / after",
         "46 / 1"],
        ["Metric sidecars (*_metrics.json) removed", "49"],
        ["Archived files the live tree does not have", "0 (clean split)"],
    ], [96 * g["mm"], 72 * g["mm"]])
    P("The single retained checkpoint is the fold-1 model that produced the "
      "headline result. Retaining only one fold's checkpoint is deliberate: "
      "the four-fold summary lives in the metrics JSON, and the checkpoints "
      "themselves are regenerable by re-running cross-validation.")
    datatable([
        ["Archived to", "Contents"],
        ["archive/artifacts_20261129/",
         "Complete snapshot of ml/artifacts before cleanup (137 files, "
         "46 checkpoints, all logs and TFLite outputs)"],
        ["archive/scratch_20261129/",
         "Stray root-level scripts (env_check.py, env_check2.py, "
         "read_serial.py)"],
        ["archive/stray_firmware_ml/",
         "A duplicate copy of the ML scripts accidentally written inside "
         "firmware/"],
    ], [56 * g["mm"], 112 * g["mm"]])
    N("archive/ is listed in .gitignore, so it is recoverable on this "
      "machine but deliberately not part of the repository history. Move it "
      "to external storage, or delete it once you are satisfied nothing "
      "needed was lost.")
    P("11.2 Restoring a pruned checkpoint", h2)
    codeblock("""
cp archive/artifacts_20261129/stage1_cv_good_6+moderate_1+poor_2_wd3.pt \\
   ml/artifacts/
""", "verify_newdata_cv.py skips folds whose checkpoint is absent rather "
        "than failing, so it still works on the pruned set.")
    P("11.3 What is tracked by git, and what is not", h2)
    P("The ignore rules deliberately keep large and generated material out "
      "of version control. Knowing which is which prevents surprises after "
      "a fresh clone.")
    datatable([
        ["Ignored (regenerated, not committed)", "Tracked"],
        ["ml/artifacts/ (models, logs, metrics)",
         "All source code"],
        ["firmware/include/aq_model_data.h, aq_norm_params.h",
         "Documentation"],
        ["data/raw/**/*.csv (the recordings)",
         "Tests"],
        ["firmware/include/secrets.h", "platformio.ini, partitions.csv"],
        ["PROGRESS.md, archive/", "data/raw/RECORDING_LOG.md"],
    ], [84 * g["mm"], 84 * g["mm"]])
    callout(
        "Consequence of the ignore rules",
        "A fresh clone has no recordings, no models and no generated "
        "headers. The pipeline must therefore be run in order &mdash; "
        "train, export, generate headers &mdash; before the firmware will "
        "compile. Copying only the source tree to a new machine will not "
        "produce a build.",
        colour=BLUE, bg=BOXBG)
    g["story"].append(PageBreak())

    # ------------------------------------------------- 12. quick ref card
    P("12. Quick reference card", h1)
    P("The whole pipeline on one page, labelled with the six stage names so "
      "it matches the way you think about the project. Preprocess has no "
      "command of its own &mdash; it runs inside train. Export and quantize "
      "are both produced by step 3.")
    codeblock("""
# ---------- WSL ----------
cd /mnt/f/All_AboutProject/air-quality-edge-ai
export PYTHONPATH=.

# [PREPROCESS check] see the data before preprocess acts on it
venv_py312/bin/python ml/scripts/check_recording.py <csv>
venv_py312/bin/python ml/scripts/band_coverage.py

# [preprocess.py runs INSIDE this step - no command of its own]
# [TRAIN] 4-fold CV -> one checkpoint per fold -> metrics JSON
venv_py312/bin/python -m ml.src.training.stage1_cv \\
    --mode-safe-folds --rotate-test \\
    --output ml/artifacts/stage1_cv_newdata.pt

# [EXPORT] PyTorch -> float32 tflite   and   [QUANTIZE] -> int8 tflite
# (one command produces BOTH files)
venv_py312/bin/python -m ml.src.training.export_stage1 \\
    --checkpoint "ml/artifacts/stage1_cv_good_7+moderate_10+poor_1_wd3.pt" \\
    --output-dir ml/artifacts --test-shift 0

# [QUANTIZE part 2] int8 model -> the two C headers the firmware needs
venv_py312/bin/python -m ml.src.training.generate_norm_params \\
    --params ml/artifacts/tflite/stage1_model_params.json \\
    --out firmware/include/aq_norm_params.h
venv_py312/bin/python -m ml.src.training.generate_model_header \\
    --tflite ml/artifacts/tflite/stage1_cnn_int8.tflite \\
    --out firmware/include/aq_model_data.h --name g_air_quality_model

# [TEST part 1] re-implement the C++ decision in Python, compare with PyTorch
venv_py312/bin/python ml/scripts/verify_firmware_logic.py \\
    --checkpoint "ml/artifacts/stage1_cv_good_7+moderate_10+poor_1_wd3.pt" \\
    --header firmware/include/aq_norm_params.h --test-shift 0

# ---------- PowerShell ----------
cd F:\\All_AboutProject\\air-quality-edge-ai\\firmware

# [FLASH] build + upload
& "$env:USERPROFILE\\.platformio\\penv\\Scripts\\pio.exe" run
& "$env:USERPROFILE\\.platformio\\penv\\Scripts\\pio.exe" run -t upload \\
    --upload-port COM3

# [TEST part 2] read the verdicts off the board
cd ..
python tools/serial_sniff.py COM3 30
""")
    P("Pass conditions, in order: the CV prints a validation split with "
      "both classes, <font face='Courier'>verify_firmware_logic.py</font> "
      "prints <font face='Courier'>RESULT: PASS</font>, the build reports "
      "SUCCESS, and the serial output eventually shows <font "
      "face='Courier'># ML ...</font> lines. If any of these is missing, "
      "stop &mdash; do not proceed to the next step.")
    gap(10)
    P("End of manual.", g["smalln"])
