from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def get_date_input(prompt: str) -> str:
    s = input(prompt).strip()
    if not s:
        return date.today().isoformat()
    try:
        parsed = datetime.strptime(s, "%Y-%m-%d").date()
        return parsed.isoformat()
    except ValueError:
        print("Invalid date format. Using today's date.")
        return date.today().isoformat()


LOG_FILE = Path(__file__).with_name("study_log.xlsx")
LEGACY_CSV_FILE = Path(__file__).with_name("study_log.csv")
SHEET_NAME = "Study Log"
HEADERS = ["date", "topic", "hours", "outcome", "notes"]

date_str = get_date_input(f"Enter the date (YYYY-MM-DD) [default: {date.today().isoformat()}]: ")

while True:
    hours_raw = input("How many hours did you study today? ").strip()
    try:
        hours = float(hours_raw)
        break
    except ValueError:
        print("Please enter a numeric value for hours (e.g. 1.5).")

topic = input("What topic did you study? ").strip()
outcome = input("What was the outcome (e.g. practiced, completed exercises)? ").strip()
notes = input("Any notes? (optional) ").strip()

record = {
    "date": date_str,
    "topic": topic,
    "hours": hours,
    "outcome": outcome,
    "notes": notes,
}

print("\n===== STUDY REPORT =====")

rows = []

if LOG_FILE.exists():
    workbook = load_workbook(LOG_FILE)
    source_sheet = workbook[SHEET_NAME] if SHEET_NAME in workbook.sheetnames else workbook.active
    existing_headers = [cell.value for cell in next(source_sheet.iter_rows(min_row=1, max_row=1))]
    for row in source_sheet.iter_rows(min_row=2, values_only=True):
        row_map = dict(zip(existing_headers, row))
        rows.append({header: row_map.get(header, "") for header in HEADERS})
else:
    workbook = Workbook()

if LEGACY_CSV_FILE.exists():
    import csv

    with LEGACY_CSV_FILE.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            rows.append({header: row.get(header, "") for header in HEADERS})

rows.append(record)

if len(workbook.sheetnames) > 0:
    for sheet_name in list(workbook.sheetnames):
        del workbook[sheet_name]

worksheet = workbook.create_sheet(title=SHEET_NAME)
worksheet.append(HEADERS)
for row in rows:
    worksheet.append([row[header] for header in HEADERS])

header_fill = PatternFill("solid", fgColor="1F4E78")
header_font = Font(color="FFFFFF", bold=True)
thin_alignment = Alignment(vertical="center")

for cell in worksheet[1]:
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = thin_alignment

for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row):
    for cell in row:
        cell.alignment = thin_alignment

for column_index, header in enumerate(HEADERS, start=1):
    column_letter = get_column_letter(column_index)
    max_length = len(header)
    for cell in worksheet[column_letter]:
        value = "" if cell.value is None else str(cell.value)
        max_length = max(max_length, len(value))
    worksheet.column_dimensions[column_letter].width = min(max_length + 2, 40)

worksheet.freeze_panes = "A2"
worksheet.auto_filter.ref = worksheet.dimensions

workbook.save(LOG_FILE)

print("Study log saved successfully.")
