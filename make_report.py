"""Builds report.pdf (approach + validation + December chart)."""
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

st = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=st["Heading1"], fontSize=18, textColor=colors.HexColor("#064A56"))
H2 = ParagraphStyle("H2", parent=st["Heading2"], fontSize=13, textColor=colors.HexColor("#064A56"), spaceBefore=10)
B = ParagraphStyle("B", parent=st["BodyText"], fontSize=10, leading=14)
BL = ParagraphStyle("BL", parent=B, leftIndent=14, bulletIndent=2)

cv = pd.read_csv("reports/cv_metrics.csv")
rows = [["Fold (train -> test)", "Model", "MAE $", "MAPE %", "MedAPE %", "MAE $ (clean)", "MAPE % (clean)"]]
for _, r in cv.iterrows():
    rows.append([r.fold.replace(" (final hold-out)", "*"), r.model, f"{r.all_MAE:.1f}", f"{r['all_MAPE_%']:.2f}",
                 f"{r['all_MedAPE_%']:.2f}", f"{r.clean_MAE:.1f}", f"{r['clean_MAPE_%']:.2f}"])
t = Table(rows, colWidths=[2.1*inch, 1.5*inch, 0.55*inch, 0.6*inch, 0.7*inch, 0.8*inch, 0.85*inch], repeatRows=1)
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                       ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                       ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F5")]),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))

def bullets(items): return [Paragraph(i, BL, bulletText="•") for i in items]

s = [Paragraph("Freight Rate Prediction - Approach Report", H1),
     Paragraph("Candidate: Alishba | Spotter ML Engineer assessment", B),
     Paragraph("1. Data split and validation approach", H2),
     Paragraph("train_test.csv covers 2025-01-01 to 2025-10-31 (48,000 loads) and validation.csv covers 2025-11-01 to 2025-12-31 "
               "(12,000 loads). The final task is therefore to predict the <b>future</b>, so a random train/test split would leak "
               "market conditions from neighbouring days and give over-optimistic scores. I used <b>forward-chaining time splits</b>: "
               "the model is only ever trained on dates strictly before the test window.", B)]
s += bullets(["Fold 1: train Jan-Apr, test May-Jun", "Fold 2: train Jan-Jun, test Jul-Aug",
              "Fold 3 (final hold-out*): train Jan-Aug, test Sep-Oct - the closest analogue of predicting Nov-Dec",
              "Test windows keep <b>every</b> row (including corrupted labels) so scores are honest; I also report a 'clean' column that excludes them.",
              "The final model is refit on all cleaned Jan-Oct data before predicting the 12,000 validation loads."])
s += [Spacer(1, 6), t, Paragraph("MAE/MAPE columns are on all rows; 'clean' excludes the ~1.4% of rows with corrupted labels.", B),
      Paragraph("2. Data-quality issues and fixes", H2)]
s += bullets(["<b>Corrupted labels (652 rows, 1.4%)</b>: rate per mile of ~0.3-0.45 or ~10-14 $/mile versus a normal 1.7-3.5. They occur evenly across months, "
              "equipment and distance, so they are noise rather than a pattern. Excluded from fitting only.",
              "<b>Negative weights (~0.6%)</b>: |weight| is symmetric and in the 5,000-47,500 range, so these are sign errors -> absolute value.",
              "<b>Missing values</b>: weight (0.6%) kept as NaN plus a missing flag; market_index (0.8%) filled with that day's median plus a flag.",
              "<b>Unseen cities</b>: validation contains 8 cities absent from training (e.g. Chicago, Charlotte, San Diego), so city names are not used; "
              "latitude/longitude and geometry features are used instead.",
              "<b>Distance</b>: checked against haversine distance; the ratio is stable (about 1.18) with a 70-mile floor on short hauls, so no repair was needed.",
              "No duplicate load_ids or duplicate rows; dates all parse."])
s += [Paragraph("3. Model choice", H2),
      Paragraph("Rate is roughly proportional to distance but with a strong non-linear rate-per-mile curve (short hauls ~2.7-3.0 $/mile, long hauls ~1.8-2.0), "
                "a premium for Reefer/Flatbed over Dry Van, and smaller effects from market_index and weight. I model <b>log(rate per mile)</b> with "
                "gradient-boosted trees (HistGradientBoostingRegressor) and multiply back by distance. This handles non-linearity and interactions, "
                "supports missing values natively, and beat a ridge regression and a median $/mile baseline in time-based validation. "
                "Dropping calendar features (month, day-of-year) <i>improved</i> forward-in-time error: the model cannot extrapolate calendar "
                "patterns to unseen months, and market_index already carries the time-varying signal.", B),
      Paragraph("4. Fixed December prediction chart", H2),
      Paragraph("Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. The chart file has no market_index or "
                "quote_signal, so I use the per-date median of those two input features from validation.csv (7-day smoothed); coordinates come from the data. "
                "No labels are used. The predicted rate is almost flat (about $794-797, roughly 2.2 $/mile) because the only inputs that vary are the "
                "market signals, which barely move in December.", B),
      Image("scorer_results/candidate_december.png", width=6.8*inch, height=6.8*inch*0.4)]
SimpleDocTemplate("report.pdf", pagesize=letter, leftMargin=0.7*inch, rightMargin=0.7*inch, topMargin=0.7*inch, bottomMargin=0.7*inch).build(s)
