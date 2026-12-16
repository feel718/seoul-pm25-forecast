"""서울시 기간별 시간평균 대기환경 정보(OA-2221) 2021~2025 연도별 zip 수집 → data/air_hourly.parquet
키 불필요. 파일 인코딩은 연도마다 다름(UTF-8/cp949) (측정일시, 권역, 측정소(25개 구), PM10, PM10 24h, PM2.5, O3, NO2, CO, SO2).
"""
import io, os, sys, zipfile, requests, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
URL = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"
SEQ = {2021: 32, 2022: 33, 2023: 34, 2024: 35, 2025: 36}
cols = ["time", "region_code", "region", "station_code", "gu", "pm10", "pm10_24h", "pm25", "o3", "no2", "co", "so2"]
frames = []
for year, seq in SEQ.items():
    r = requests.post(URL, data=dict(infId="OA-2221", seqNo="", seq=str(seq), infSeq="3"),
                      headers={"Referer": "https://data.seoul.go.kr/"}, timeout=600)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    raw = z.read(z.namelist()[0])
    try:  # 2021~2024 파일은 UTF-8, 2025 파일은 cp949
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("cp949", errors="replace")
    df = pd.read_csv(io.StringIO(txt), dtype=str)
    df.columns = cols
    frames.append(df); print(year, len(df), flush=True)
a = pd.concat(frames, ignore_index=True)
a["time"] = pd.to_datetime(a["time"], format="%Y%m%d%H%M")
for c in cols[5:]:
    a[c] = pd.to_numeric(a[c], errors="coerce")
a = a.drop_duplicates(["time", "gu"]).sort_values(["time", "gu"])
os.makedirs(OUT, exist_ok=True)
a.to_parquet(f"{OUT}/air_hourly.parquet", index=False)
print(a.shape, a["gu"].nunique(), a["time"].min(), a["time"].max())
print(a[cols[5:]].isna().mean().round(3).to_dict())
