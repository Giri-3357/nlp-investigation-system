"""Regenerates sample_report.pdf (needs `pip install reportlab`). The PDF is committed, so tests don't need this."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGES = [
    ["Letter to shareholders",
     "Fiscal 2023 was a year of transition for Acme Corp. Revenue was",
     "$26.9 billion, and data center revenue grew 41% as customers",
     "expanded their accelerated computing capacity."],
    ["Sustainability",
     "Our Scope 1 and Scope 2 emissions were 120,000 metric tons of CO2e",
     "in calendar 2023. Scope 3 emissions, mainly from manu-",
     "facturing by our suppliers, were 6.1 million metric tons."],
    ["Customers and suppliers",
     "Beta Systems Inc. remained our largest customer. We source wafers",
     "from two foundry partners and advanced packaging from three suppliers."],
    ["Outlook",
     "We expect continued demand for data center products in fiscal 2024."],
]


def main(out=Path(__file__).with_name("sample_report.pdf")):
    c = canvas.Canvas(str(out), pagesize=A4)
    width, height = A4
    for n, lines in enumerate(PAGES, start=1):
        c.setFont("Helvetica", 9)
        c.drawString(50, height - 40, "Acme Corp Annual Report 2023")            # running header
        c.drawString(50, 30, f"Acme Corp | Annual Report 2023 | {n}")         # running footer
        c.setFont("Helvetica", 11)
        y = height - 100
        for line in lines:
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
