"""Regenerates sample_two_column.pdf (needs reportlab): a full-width heading, a two-column block and a
three-column block per page, plus a running header and footer. The PDF is committed."""
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
W, H = A4
left = ["Our Steering Committee sets the sustainability", "strategy and reviews progress every quarter.", "It reports to the Nominating and Corporate", "Governance Committee of the board, which", "oversees climate and ethics topics."]
right = ["Accelerated computing helps researchers model", "wildfires and protect wildlife habitats.", "Partners use our platforms to improve the", "efficiency of energy-intensive industries", "such as manufacturing and utilities."]
third = ["Water use at our offices fell by twelve", "percent compared with the prior year.", "We source renewable electricity for most", "of our global operations and data centers."]
c = canvas.Canvas("/home/claude/investigator/tests/fixtures/sample_two_column.pdf", pagesize=A4)
for p in range(1, 4):
    c.setFont("Helvetica", 8); c.drawString(50, H - 30, "Acme Sustainability Report 2024")
    c.drawString(50, 25, f"Sustainability Report | {p}")
    c.setFont("Helvetica-Bold", 14); c.drawString(50, H - 70, ["Governance and Impact Overview", "Climate and Energy", "Water and Waste"][p - 1])
    c.setFont("Helvetica", 10)
    y0 = H - 110
    for i, line in enumerate(left):  c.drawString(50, y0 - 14 * i, line)
    for i, line in enumerate(right): c.drawString(310, y0 - 14 * i, line)
    # a second block lower on the page: three columns
    y1 = H - 260
    for i, line in enumerate(left[:4]):  c.drawString(40, y1 - 14 * i, line[:30])
    for i, line in enumerate(right[:4]): c.drawString(220, y1 - 14 * i, line[:30])
    for i, line in enumerate(third):     c.drawString(400, y1 - 14 * i, line[:30])
    c.showPage()
c.save()
