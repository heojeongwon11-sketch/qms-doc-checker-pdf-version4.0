import io
import re
import os
from collections import Counter
from typing import Any, Dict, List
import easyocr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import openpyxl
import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

# EasyOCR 엔진 로드 (PyTorch)
print("[System] EasyOCR 엔진 로드 중...")
reader = None
ocr_load_error = None
try:
  reader = easyocr.Reader(['ko', 'en'], gpu=False)
  print("[System] EasyOCR 로드 완료.")
except Exception as e:
  ocr_load_error = str(e)
  print(f"[Warning] EasyOCR 로드 실패: {e}")
  print("[Warning] 이 경우 이미지/스캔 PDF 인식이 항상 0건으로 반환됩니다.")
  print("[Warning] torch/easyocr 설치 상태와 최초 실행 시 모델 다운로드(인터넷 필요, ~/.EasyOCR 캐시)를 확인하세요.")

app = FastAPI(
    title="QMS Common Document Schema Parser API", version="6.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_unit_from_str(text: str) -> str:
  unit_match = re.search(
      r'(mm/s|mm/min|cm/s|cm/min|kgf?/cm[2²]|kgf?/㎠|m[3³]/h|l/min|kgf?\.cm|'
      r'mpa|rpm|hz|℃|°c|degc|bar|shot|sec|초|ea|mm|cm|%|v|a|s)',
      text,
      re.I,
  )
  return unit_match.group(0) if unit_match else ''


def parse_cells_to_common_item(
    cells: List[Dict[str, Any]], page_num: int = 1
) -> Dict[str, Any]:
  """행(Row) 내부 셀 목록을 공통 문서 구조(Common Schema) 규격으로 변환"""
  texts = [c['text'].strip() for c in cells if c['text'].strip()]
  confidences = [c.get('confidence', 1.0) for c in cells if c['text'].strip()]
  avg_conf = sum(confidences) / len(confidences) if confidences else 1.0

  if not texts:
    return None

  # 헤더/관리 행 무시. 설비일상점검표처럼 날짜 컬럼(1~31일)이 붙는 문서는 헤더 행
  # 하나가 30개 넘는 셀을 갖게 되므로, 셀 개수로 헤더 여부를 제한하지 않고
  # "첫 텍스트가 헤더/관리용 단어로 시작하는지"만으로 판단한다.
  first_concat = ''.join(texts).replace(' ', '')
  if re.search(
      r'^(구분|no|번호|점검항목|검사항목|작업조건|규격|관리기준|공정명|'
      r'작업자확인|관리자확인|검토|승인|설비기종|설비호기|점검방법|점검시간|'
      r'점검및특이사항|수치로확인)',
      first_concat,
      re.I,
  ):
    return None

  # 맨 앞 셀들이 실제 항목명이 아니라 "번호"(순수 숫자)나 "X/O 같은 체크 마커"인
  # 문서가 있다 (예: 셋업&일일 성형 조건 기록지의 "No | S1/R | S2 | 검사항목..."
  # 컬럼 구조 - 항목에 따라 마커가 1개일 수도, 2개 연속일 수도 있다).
  # 이런 마커 셀을 keyword로 써버리면 매칭이 통째로 실패하므로, 마커가 몇 개
  # 연속으로 나오든 "의미있는 텍스트로 보이는" 첫 셀을 만날 때까지 건너뛴다.
  def _looks_like_real_keyword(s):
    return bool(re.search(r'[가-힣]{2,}', s)) or bool(re.search(r'[A-Za-z]{3,}', s))

  keyword_idx = 0
  # 맨 앞 셀이 "번호(No)" 컬럼인 문서가 많다 (예: 작업조건기록지의 1~36번
  # 검사항목). 이 번호를 별도로 기록해두면, 프론트엔드에서 "번호가 있는
  # 진짜 항목 행"과 "번호 없이 섞여 들어온 제목/범례/작성기준 문구"를
  # 구분해서 필터링할 수 있다.
  row_number = None
  if re.match(r'^\d+$', texts[0]):
    row_number = int(texts[0])
  while keyword_idx < len(texts) - 1 and not _looks_like_real_keyword(texts[keyword_idx]):
    keyword_idx += 1
  keyword = texts[keyword_idx]

  keyword = (
      re.sub(r'^[\d.\s\-_()]+', '', keyword).replace(':', '').strip()
  )

  spec = '-'
  lower, nominal, upper = '', '', ''
  unit = ''

  # 규격 관련 셀 후보들을 종류별로 분류한다.
  # 관리항목|규격치|공차|단위 형태의 문서(예: 작업조건기록지)는 컬럼 순서상
  # "단위"나 "공차"가 "규격치(공칭값)"보다 뒤(오른쪽)에 오는데, 예전처럼
  # 오른쪽부터 훑어 처음 걸리는 숫자 셀을 그냥 규격으로 채택하면 정작 중요한
  # 공칭값(예: 235)이 사라지고 공차(예: +5)만 남는 문제가 있었다.
  # -> 범위(~) / 공칭값(순수 숫자) / 공차(±,+,- 로 시작) / 단위(숫자 없음)로
  #    구분해서 인식한 뒤, 공칭값+공차가 둘 다 있으면 "공칭값 ± 공차"로 합친다.
  # keyword_idx(항목번호 또는 항목명으로 소비된 셀)는 규격 후보에서 제외한다.
  # (텍스트 비교가 아니라 인덱스로 제외해야, 항목번호 "5"가 우연히 진짜
  # 공칭값처럼 다시 숫자로 잡히는 걸 막을 수 있다)
  range_cell = None
  nominal_cell = None
  tolerance_cell = None

  for idx, cell_text in enumerate(texts):
    if idx <= keyword_idx:
      continue

    has_digit = bool(re.search(r'\d', cell_text))
    found_unit = extract_unit_from_str(cell_text)

    # 숫자가 전혀 없고 단위 텍스트만 있는 셀(예: "℃" 단독)은 unit으로만 쓰고
    # spec 후보에서는 제외한다 (예전엔 이런 셀이 spec으로 잘못 채택되곤 했다).
    if found_unit and not has_digit:
      if not unit:
        unit = found_unit
      continue

    if found_unit and not unit:
      unit = found_unit

    if not has_digit:
      continue

    range_match = re.search(
        r'([-+]?\d+(?:\.\d+)?)\s*[~\-–]\s*([-+]?\d+(?:\.\d+)?)', cell_text
    )
    if range_match and range_cell is None:
      range_cell = cell_text
      continue

    if re.match(r'^[±\+\-]\s*\d+(?:\.\d+)?$', cell_text) and tolerance_cell is None:
      tolerance_cell = cell_text
      continue

    # "75 / 55 / 45" 처럼 슬래시로 여러 값이 나열된 셀 (예: 사출속도1/2/3이
    # 대상문서에는 한 항목으로 합쳐져 있는 경우). 공차와 합쳐지면
    # "75/55/45 ± 10" 형태가 되어, 관리계획서의 "사출속도1","사출속도2"처럼
    # 번호가 붙은 키워드와 인덱스로 매칭할 때 그대로 활용된다.
    if re.match(r'^\d+(?:\.\d+)?(\s*/\s*\d+(?:\.\d+)?)+$', cell_text) and nominal_cell is None:
      nominal_cell = re.sub(r'\s*/\s*', '/', cell_text)
      continue

    if re.match(r'^\d+(?:\.\d+)?$', cell_text) and nominal_cell is None:
      nominal_cell = cell_text

  # 우선순위: 범위(~) > 공칭값+공차 조합 > 공칭값만 > 공차만
  if range_cell:
    spec = range_cell
    nums = re.findall(r'[-+]?\d*\.\d+|\d+', range_cell)
    if len(nums) == 1:
      nominal = nums[0]
    elif len(nums) >= 2:
      lower, upper = nums[0], nums[-1]
  elif nominal_cell and tolerance_cell:
    tol_num = re.sub(r'^[±\+\-]\s*', '', tolerance_cell)
    spec = f'{nominal_cell} ± {tol_num}'
    nominal = nominal_cell
  elif nominal_cell:
    spec = nominal_cell
    nominal = nominal_cell
  elif tolerance_cell:
    spec = tolerance_cell
    nums = re.findall(r'\d+(?:\.\d+)?', tolerance_cell)
    if nums:
      nominal = nums[0]

  # 노이즈 필터: 규격/수치 정보를 전혀 못 찾았고, keyword도 의미있는 텍스트가
  # 아닌 행은 실제 점검항목이 아닐 가능성이 높다. 예:
  #  - "건조기" 단독 행 (구분 병합 셀이 중앙 위치 때문에 별도 행으로 떨어져나온 경우)
  #  - "O" 체크마크만 몇 개 모인 행 (날짜 컬럼 값들이 y좌표 미세 오차로 쪼개진 경우)
  # keyword+spec 매칭에 아무 도움도 안 되므로 건수 부풀리기를 막기 위해 제외한다.
  has_real_keyword = _looks_like_real_keyword(keyword)
  if spec == '-' and (len(texts) == 1 or not has_real_keyword):
    return None

  return {
      'keyword': keyword,
      'specification': spec,
      'lower': lower,
      'nominal': nominal,
      'upper': upper,
      'unit': unit,
      'inspection_cycle': '-',
      'source_page': page_num,
      'confidence': round(avg_conf, 4),
      'row_number': row_number,
  }


def extract_spatial_rows_from_pil(
    pil_img: Image.Image, page_num: int = 1
) -> Dict[str, Any]:
  """EasyOCR detail=1 (bbox, text, conf) 데이터를 이용한 공간 좌표 기반 행 클러스터링.
  반환값: {'items': [keyword+spec 축약 결과], 'raw_rows': [원본 행 텍스트 그리드]}
  raw_rows는 마모도 검사 기준표처럼 한 줄에 여러 섹션(체크링/스크류)이 나란히
  붙어있는 경우처럼, keyword+spec 축약만으로는 구분이 안 되는 문서를 위해 보존한다."""
  if not reader:
    raise RuntimeError(
        'OCR 엔진(EasyOCR)이 로드되지 않았습니다. 서버 시작 로그를 확인하세요. '
        f'(원인: {ocr_load_error})'
    )

  buf = io.BytesIO()
  pil_img.save(buf, format='PNG')
  raw_results = reader.readtext(buf.getvalue(), detail=1)

  if not raw_results:
    return {'items': [], 'raw_rows': []}

  items = []
  for bbox, text, confidence in raw_results:
    y_center = (bbox[0][1] + bbox[2][1]) / 2.0
    x_left = bbox[0][0]
    height = abs(bbox[2][1] - bbox[0][1])

    items.append({
        'x': round(x_left, 1),
        'y': round(y_center, 1),
        'height': round(height, 1),
        'text': text.strip(),
        'confidence': float(confidence),
    })

  items.sort(key=lambda item: item['y'])

  grouped_items = []
  raw_rows: List[List[str]] = []
  curr_row = []
  curr_y = None

  def flush_row(row):
    row.sort(key=lambda it: it['x'])
    raw_rows.append([it['text'] for it in row])
    parsed = parse_cells_to_common_item(row, page_num)
    if parsed and parsed['keyword']:
      grouped_items.append(parsed)

  for item in items:
    if curr_y is None or abs(item['y'] - curr_y) < max(
        12.0, item['height'] * 0.65
    ):
      curr_row.append(item)
      curr_y = (
          item['y'] if curr_y is None else (curr_y + item['y']) / 2.0
      )
    else:
      flush_row(curr_row)
      curr_row = [item]
      curr_y = item['y']

  if curr_row:
    flush_row(curr_row)

  return {'items': grouped_items, 'raw_rows': raw_rows}


def get_column_boundaries_from_table(table) -> List[float]:
  """pdfplumber Table 객체에서 컬럼 경계(x좌표 리스트)를 뽑아낸다.
  헤더 행은 병합 셀 때문에 컬럼 수가 데이터 행보다 적게 잡히는 경우가 흔하므로,
  셀 개수가 가장 많은(=가장 세분화된) 행을 기준으로 경계를 잡는다."""
  try:
    if not table.rows:
      return None
    best_row = max(
        table.rows,
        key=lambda r: sum(1 for c in r.cells if c is not None),
    )
    xs = sorted({c[0] for c in best_row.cells if c is not None})
    if not xs:
      return None
    xs.append(table.bbox[2])  # 표 우측 끝 = 마지막 컬럼의 오른쪽 경계
    return xs
  except Exception as e:
    print(f'[pdfplumber Warning] 컬럼 경계 추출 실패: {e}')
    return None


def find_best_tables(page, table_settings_variants):
  """여러 인식 전략을 순서대로 시도해서 처음으로 표를 찾은 결과를 반환"""
  for settings in table_settings_variants:
    try:
      found = page.find_tables(table_settings=settings) if settings else page.find_tables()
    except Exception as e:
      print(f'[pdfplumber Warning] 표 탐색 전략 실패({settings}): {e}')
      found = []
    if found:
      return found
  return []


def process_pdf_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  items_output = []
  raw_rows: List[List[str]] = []
  warning = None
  ocr_needed_pages: List[int] = []
  pending_rows: List = []  # (page_num, row_cells) 튜플 목록
  misaligned_row_count = 0

  # 1. Digital PDF First (pdfplumber) - 페이지 단위로 표가 있는지 확인
  total_pages = 0
  # 선(테두리) 기반 인식이 실패할 경우를 대비한 대체 전략들.
  # 1) 기본값: 표 테두리 선을 따라 셀을 인식 (가장 정확, 테두리 있는 표에 적합)
  # 2) text 전략: 선이 없어도 "텍스트가 세로/가로로 정렬된 간격"만으로 표를 추정
  #    (엑셀→PDF 변환 시 눈금선 인쇄를 껐어도 텍스트 레이어가 살아있으면 동작)
  table_settings_variants = [
      None,
      {'vertical_strategy': 'text', 'horizontal_strategy': 'text'},
  ]

  # 같은 표가 여러 페이지에 걸쳐 이어질 때, pdfplumber는 페이지마다 선/여백을
  # 독립적으로 다시 스캔하기 때문에 컬럼 폭이 동일한 표인데도 페이지마다 인식되는
  # 컬럼 개수가 미묘하게 달라질 수 있다. 실제로는 같은 표이므로 폭이 다를 이유가 없다.
  # -> 표를 처음 찾은 페이지에서 "컬럼 경계(x좌표)"를 한 번만 확정하고,
  #    이후 페이지들은 그 경계를 그대로 강제 적용(explicit_vertical_lines)해서
  #    페이지마다 다시 추측하지 않고 항상 동일한 컬럼 구조로 나눈다.
  locked_col_boundaries = None

  try:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
      total_pages = len(pdf.pages)
      for idx, page in enumerate(pdf.pages):
        page_num = idx + 1

        found_tables = []
        if locked_col_boundaries:
          explicit_settings = {
              'vertical_strategy': 'explicit',
              'explicit_vertical_lines': locked_col_boundaries,
              'horizontal_strategy': 'text',
          }
          try:
            found_tables = page.find_tables(table_settings=explicit_settings)
          except Exception as e:
            print(f'[pdfplumber Warning] page {page_num} 고정 컬럼 경계 적용 실패: {e}')
            found_tables = []

        if not found_tables:
          # 경계가 아직 없거나(첫 표를 찾는 중), 고정 경계로도 이 페이지에서
          # 표를 못 찾았을 때(예: 페이지 여백이 달라 표 위치 자체가 다른 경우) 재탐색
          found_tables = find_best_tables(page, table_settings_variants)
          if locked_col_boundaries is None and found_tables:
            boundaries = get_column_boundaries_from_table(found_tables[0])
            if boundaries and len(boundaries) >= 3:
              locked_col_boundaries = boundaries

        page_had_items = False
        if found_tables:
          for table in found_tables:
            extracted_rows = table.extract()
            if not extracted_rows:
              continue
            for row in extracted_rows:
              row_cells = [str(c).strip() if c is not None else '' for c in row]
              pending_rows.append((page_num, row_cells))
              page_had_items = True
        # 이 페이지에서 표를 못 찾았으면(테두리도 없고 텍스트 정렬로도 표 추정 실패,
        # 즉 진짜 스캔 이미지일 가능성이 높음) 문서 전체가 아니라
        # "이 페이지만" OCR 폴백 대상으로 표시
        if not page_had_items:
          ocr_needed_pages.append(page_num)
  except Exception as e:
    print(f'[pdfplumber Warning] {e}')
    warning = f'PDF 텍스트 레이어 분석 실패, OCR로 전체 페이지 재시도합니다: {e}'
    ocr_needed_pages = []  # 페이지 수를 모르므로 전체를 아래에서 새로 처리
    pending_rows = []
    total_pages = 0

  # 컬럼 경계를 고정했음에도 여전히 남아있을 수 있는 소수의 어긋난 행에 대한
  # 최종 안전장치: 컬럼 수 최빈값을 기준으로 패딩/절단 (데이터 행이 압도적으로
  # 많으므로 최빈값이 진짜 표 구조를 대표함)
  reference_col_count = None
  if pending_rows:
    length_counts = Counter(len(cells) for _, cells in pending_rows)
    reference_col_count = length_counts.most_common(1)[0][0]

  for page_num, row_cells in pending_rows:
    if reference_col_count and len(row_cells) != reference_col_count:
      misaligned_row_count += 1
      if len(row_cells) < reference_col_count:
        row_cells = row_cells + [''] * (reference_col_count - len(row_cells))
      else:
        row_cells = row_cells[:reference_col_count]

    # 관리계획서처럼 컬럼이 많은 문서(공정명/제품특성/공정특성/작업요소/
    # 규격/관리기록방법/평가방법/샘플크기/S1~E 등)는 keyword+spec 두 값으로
    # 뭉개면 정보가 사라지므로, 원본 행(raw grid)을 그대로 보존해서 함께 반환.
    # 프론트엔드는 이 raw_rows를 엑셀 시트와 동일한 방식(컬럼 헤더 인식)으로 파싱한다.
    raw_rows.append(row_cells)

    cleaned = [
        {'text': c, 'confidence': 1.0}
        for c in row_cells
        if c
    ]
    parsed = parse_cells_to_common_item(cleaned, page_num)
    if parsed and parsed['keyword']:
      items_output.append(parsed)

  # 2. Scanned / Image 페이지 Fallback (pypdfium2 + EasyOCR detail=1)
  #    - pdfplumber가 표를 찾지 못한 "그 페이지들만" OCR로 보완
  #    - OCR 공간 클러스터링은 표 경계선이 없는 스캔본이라 컬럼 정합이 pdfplumber만큼
  #      정확하지 않으므로, 관리계획서용 raw_rows와는 별도 키(ocr_raw_rows)로 보존한다.
  ocr_raw_rows: List[List[str]] = []
  try:
    pdf_doc = pdfium.PdfDocument(file_bytes)
    pages_to_ocr = ocr_needed_pages if total_pages else list(range(1, len(pdf_doc) + 1))
    if pages_to_ocr:
      for page_num in pages_to_ocr:
        idx = page_num - 1
        pil_img = pdf_doc[idx].render(scale=2).to_pil()
        ocr_result = extract_spatial_rows_from_pil(pil_img, page_num)
        items_output.extend(ocr_result['items'])
        ocr_raw_rows.extend(ocr_result['raw_rows'])
  except RuntimeError as e:
    # OCR 엔진 미로드 등, OCR 자체가 불가능한 경우
    warning = str(e)
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'PDF processing failed: {str(e)}'
    )

  if misaligned_row_count:
    align_warning = (
        f'전체 {len(pending_rows)}개 행 중 {misaligned_row_count}개 행에서 '
        f'컬럼 수가 기준(최빈값 {reference_col_count}개)과 달라 자동 보정했습니다. '
        f'(주로 병합 셀이 있는 헤더 행일 가능성이 높지만, 데이터 행이라면 해당 부분을 확인해주세요)'
    )
    warning = f'{warning} {align_warning}' if warning else align_warning

  result = {
      'status': 'success',
      'file_type': 'pdf',
      'filename': filename,
      'items': items_output,
  }
  if raw_rows:
    result['raw_rows'] = raw_rows
  if ocr_raw_rows:
    result['ocr_raw_rows'] = ocr_raw_rows
  if warning:
    result['warning'] = warning
  return result


def process_image_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  try:
    img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'Image processing failed: {str(e)}'
    )

  result = {
      'status': 'success',
      'file_type': 'image',
      'filename': filename,
      'items': [],
  }
  try:
    ocr_result = extract_spatial_rows_from_pil(img, page_num=1)
    result['items'] = ocr_result['items']
    if ocr_result['raw_rows']:
      result['ocr_raw_rows'] = ocr_result['raw_rows']
  except RuntimeError as e:
    # OCR 엔진 미로드: 빈 결과를 "정상"처럼 보내지 않고 경고로 명시
    result['warning'] = str(e)
  return result


def process_excel_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  try:
    ext = os.path.splitext(filename)[1].lower()
    items_output = []

    if ext == '.csv':
      df = pd.read_csv(io.BytesIO(file_bytes)).fillna('')
      rows = df.values.tolist()
    else:
      excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
      df = pd.read_excel(excel_file, sheet_name=0).fillna('')
      rows = df.values.tolist()

    for r in rows:
      cleaned = [
          {'text': str(c).strip(), 'confidence': 1.0} for c in r if str(c).strip()
      ]
      parsed = parse_cells_to_common_item(cleaned, page_num=1)
      if parsed and parsed['keyword']:
        items_output.append(parsed)

    return {
        'status': 'success',
        'file_type': 'excel',
        'filename': filename,
        'items': items_output,
    }
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'Excel processing failed: {str(e)}'
    )


@app.get('/api/health')
@app.get('/health')
async def health_check():
  return {
      'status': 'ok',
      'ocr_engine_loaded': reader is not None,
      'ocr_load_error': ocr_load_error,
  }


@app.post('/api/upload')
@app.post('/upload')
async def upload_file(
    file: UploadFile = File(...), doc_key: str = Form(default='wc')
):
  file_bytes = await file.read()
  ext = os.path.splitext(file.filename)[1].lower()

  if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
    res = process_image_common(file_bytes, file.filename)
  elif ext == '.pdf':
    res = process_pdf_common(file_bytes, file.filename)
  elif ext in ['.xlsx', '.xls', '.csv']:
    res = process_excel_common(file_bytes, file.filename)
  else:
    raise HTTPException(
        status_code=400, detail='Unsupported file format.'
    )

  res['doc_key'] = doc_key
  return res


if __name__ == '__main__':
  import uvicorn

  uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=True)