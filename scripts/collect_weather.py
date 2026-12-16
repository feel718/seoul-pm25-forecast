"""기상청 지상(ASOS) 시간자료 2021-01 ~ 2025-12 수집 → data/weather_hourly.parquet
지점: 서울(108), 인천(112), 백령도(102: 서해 상류, 국외 유입 신호), 수원(119).
환경변수 DATA_GO_KR_KEY 필요(data.go.kr 15057210 활용신청). 한 번에 999행 → 한 달씩.
"""
import os, sys, time, requests, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
KEY = os.environ["DATA_GO_KR_KEY"]
URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
STN = {"108": "seoul", "112": "incheon", "102": "baengnyeong", "119": "suwon"}
keep = {"tm": "time", "stnId": "stn", "ta": "temp", "rn": "rain", "hm": "humid", "ws": "wind_speed",
        "wd": "wind_dir", "pa": "pressure", "td": "dewpoint", "vs": "visibility", "dc10Tca": "cloud", "dsnw": "snow_depth"}
from concurrent.futures import ThreadPoolExecutor

def fetch(job):
        stn, start = job
        end = start + pd.offsets.MonthEnd(0)
        p = dict(serviceKey=KEY, pageNo=1, numOfRows=999, dataType="JSON", dataCd="ASOS", dateCd="HR",
                 startDt=start.strftime("%Y%m%d"), startHh="00", endDt=end.strftime("%Y%m%d"), endHh="23", stnIds=stn)
        items = []
        for t in range(6):
            try:
                r = requests.get(URL, params=p, timeout=60)
                items = r.json()["response"]["body"]["items"]["item"]; break
            except Exception:
                time.sleep(3 + t * 3)
        print(stn, start.date(), len(items), flush=True)
        return [{k: it.get(k) for k in keep} for it in items]

jobs = [(s, m) for s in STN for m in pd.date_range("2021-01-01", "2025-12-01", freq="MS")]
with ThreadPoolExecutor(8) as ex:
    rows = [r for part in ex.map(fetch, jobs) for r in part]
w = pd.DataFrame(rows).rename(columns=keep)
w["time"] = pd.to_datetime(w["time"])
w["stn"] = w["stn"].map(STN)
for c in list(keep.values())[2:]:
    w[c] = pd.to_numeric(w[c], errors="coerce")
w[["rain", "snow_depth"]] = w[["rain", "snow_depth"]].fillna(0)
os.makedirs(OUT, exist_ok=True)
w.to_parquet(f"{OUT}/weather_hourly.parquet", index=False)
print(w.shape); print(w.groupby("stn").size())
print(w.isna().mean().round(3).to_dict())
