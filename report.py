from datetime import datetime, timezone

from fpdf import FPDF

from profiles import NAMES


def band(score):
    return "Low" if score < 0.3 else "Moderate" if score < 0.7 else "High"


def explain(score):
    return {"Low": "A low score can still occur on a positive example.",
            "Moderate": "The score falls in the middle band. Compare it with the classification threshold.",
            "High": "A high score can still be a false positive."}[band(score)]


def make_pdf(results):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_text_color(17, 55, 74)
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 14, "Health Risk Analyzer", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, "Fictional examples  /  " + datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC"),
                   new_x="LMARGIN")
    pdf.multi_cell(0, 7, "Educational model scores only. These are not personal probabilities, diagnoses or medical advice.",
                   new_x="LMARGIN")
    for key, score in results.items():
        pdf.ln(7)
        pdf.set_fill_color(223, 244, 239)
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 12, f"  {NAMES[key]}     {score:.2%}     {band(score)} score",
                 fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 8, explain(score), new_x="LMARGIN")
    pdf.ln(10)
    pdf.multi_cell(0, 7, "Display bands use the unrounded class-1 score. Low is below 30%, moderate is 30% to below 70%, and high is 70% or above. The classifier selects class 1 above 50%. Each model uses a different dataset.")
    pdf.ln(6)
    pdf.set_text_color(0, 100, 95)
    for topic, slug in [("Physical activity", "physical-activity"), ("Healthy diet", "healthy-diet")]:
        pdf.cell(0, 7, "WHO guide - " + topic, new_x="LMARGIN", new_y="NEXT",
                 link="https://www.who.int/news-room/fact-sheets/detail/" + slug)
    return bytes(pdf.output())
