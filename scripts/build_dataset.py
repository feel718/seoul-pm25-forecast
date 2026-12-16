"""시간별 대기질·날씨 → (1) 구×날짜 패널(LightGBM용) (2) 72시간 시퀀스(딥러닝용)
예측 시점: 날짜 d의 17시. 입력은 d 16시 측정값까지. 목표: d+1 하루 평균 PM2.5(구별).
usage: python build_dataset.py <data_dir>
"""
import sys, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "data"
air = pd.read_parquet(f"{D}/air_hourly.parquet")
wx = pd.read_parquet(f"{D}/weather_hourly.parquet")
GU = sorted(air.gu.unique())
hours = pd.date_range("2021-01-01", "2025-12-31 23:00", freq="h")

# ---------- 대기질: 시간 × 구 행렬 ----------
pm25 = air.pivot(index="time", columns="gu", values="pm25").reindex(hours)[GU]
pm25_raw = pm25.copy()
# 결측: 짧은 공백은 보간, 그 외는 그 시각 서울 평균 × 구 보정비
pm25 = pm25.interpolate(limit=3, limit_area="inside")
ratio = (pm25.div(pm25.mean(axis=1), axis=0)).median()
pm25 = pm25.fillna(pd.DataFrame(np.outer(pm25.mean(axis=1), ratio), index=hours, columns=GU))
pm25 = pm25.ffill().bfill()
other = {}
for c in ["pm10", "o3", "no2", "co", "so2"]:
    other[c] = air.pivot(index="time", columns="gu", values=c).reindex(hours).mean(axis=1).interpolate(limit=6).ffill().bfill()
other = pd.DataFrame(other)
pm10_gu = air.pivot(index="time", columns="gu", values="pm10").reindex(hours)[GU].interpolate(limit=3).ffill().bfill()
no2_gu = air.pivot(index="time", columns="gu", values="no2").reindex(hours)[GU].interpolate(limit=3).ffill().bfill()

# ---------- 날씨: 시간 × (지점·변수) ----------
wx = wx.drop_duplicates(["time", "stn"])
rad = np.deg2rad(wx["wind_dir"])
wx["u"] = -wx["wind_speed"] * np.sin(rad)   # 동쪽으로 부는 성분(+ = 서풍)
wx["v"] = -wx["wind_speed"] * np.cos(rad)   # 북쪽으로 부는 성분(+ = 남풍)
wx["dpd"] = wx["temp"] - wx["dewpoint"]      # 기온-이슬점 차(작을수록 습하고 정체)
WV = ["temp", "humid", "wind_speed", "u", "v", "pressure", "dpd", "visibility", "rain", "cloud"]
W = wx.pivot(index="time", columns="stn", values=WV).reindex(hours)
W.columns = [f"{s}_{v}" for v, s in W.columns]
W = W.interpolate(limit=6, limit_area="inside").ffill().bfill()
for c in W.columns:
    if c.endswith("_rain"):
        W[c] = W[c].fillna(0)

# ---------- 날짜별 집계 ----------
days = pd.date_range("2021-01-04", "2025-12-31", freq="D")  # 앞 사흘은 시차 변수를 못 만들어 제외
def win(df, d, h0, h1):  # d일 h0~h1시
    return df.loc[d + pd.Timedelta(hours=h0): d + pd.Timedelta(hours=h1)]
dm = pm25_raw.resample("D").mean()                 # 구별 일평균(원자료)
dn = pm25_raw.resample("D").count()
target = dm.where(dn >= 18).shift(-1)              # 내일 일평균 (유효 18시간 이상)
daymean_f = pm25.resample("D").mean()
seoul_h = pm25.mean(axis=1)

rows = []
Wd = {}
for d in days:
    t16 = d + pd.Timedelta(hours=16)
    p = win(pm25, d, 0, 16); pl = win(pm25, d, 12, 16)
    s = dict(date=d)
    s["seoul_today"] = p.values.mean(); s["seoul_16h"] = seoul_h.loc[t16]
    s["seoul_max_today"] = seoul_h.loc[d:t16].max()
    s["seoul_trend_6h"] = seoul_h.loc[t16] - seoul_h.loc[t16 - pd.Timedelta(hours=6)]
    s["seoul_yday"] = daymean_f.loc[d - pd.Timedelta(days=1)].mean()
    s["west_today"] = p[["강서구", "양천구", "구로구", "마포구", "은평구"]].values.mean()
    o = win(other, d, 0, 16).mean()
    for c in other.columns: s[f"seoul_{c}_today"] = o[c]
    s["pm25_pm10_ratio"] = s["seoul_today"] / max(o["pm10"], 1)
    w16 = W.loc[t16]; wday = win(W, d, 0, 16)
    for st in ["seoul", "incheon", "baengnyeong", "suwon"]:
        for v in ["u", "v", "wind_speed", "humid", "visibility", "dpd"]:
            s[f"{st}_{v}_16h"] = w16[f"{st}_{v}"]
        s[f"{st}_vis_mean_today"] = wday[f"{st}_visibility"].mean()
        s[f"{st}_rain_today"] = wday[f"{st}_rain"].sum()
    s["seoul_temp_16h"] = w16["seoul_temp"]; s["seoul_pressure_16h"] = w16["seoul_pressure"]
    s["seoul_pressure_chg24"] = w16["seoul_pressure"] - W.loc[t16 - pd.Timedelta(hours=24), "seoul_pressure"]
    s["seoul_temp_chg24"] = w16["seoul_temp"] - W.loc[t16 - pd.Timedelta(hours=24), "seoul_temp"]
    s["by_u_mean_today"] = wday["baengnyeong_u"].mean(); s["by_v_mean_today"] = wday["baengnyeong_v"].mean()
    # 조건 B: 내일 실측 날씨(완벽한 기상예보 가정)
    tw = win(W, d + pd.Timedelta(days=1), 0, 23)
    for st in ["seoul", "baengnyeong"]:
        for v in ["u", "v", "wind_speed", "humid", "temp", "dpd", "visibility"]:
            s[f"tmr_{st}_{v}"] = tw[f"{st}_{v}"].mean()
        s[f"tmr_{st}_rain"] = tw[f"{st}_rain"].sum()
    s["tmr_seoul_pressure_chg"] = tw["seoul_pressure"].mean() - w16["seoul_pressure"]
    rows.append(s)
    # 구별 값
    Wd[d] = dict(today=p.mean(), h16=pm25.loc[t16], late=pl.mean(),
                 maxv=p.max(), yday=daymean_f.loc[d - pd.Timedelta(days=1)],
                 d2=daymean_f.loc[d - pd.Timedelta(days=2)],
                 pm10=win(pm10_gu, d, 0, 16).mean(), no2=win(no2_gu, d, 0, 16).mean())
common = pd.DataFrame(rows).set_index("date")

panel = []
for d in days:
    v = Wd[d]
    g = pd.DataFrame({"gu": GU, "pm_today": v["today"].values, "pm_16h": v["h16"].values,
                      "pm_12_16h": v["late"].values, "pm_max_today": v["maxv"].values,
                      "pm_yday": v["yday"].values, "pm_d2": v["d2"].values,
                      "pm10_today": v["pm10"].values, "no2_today": v["no2"].values})
    g["date"] = d
    panel.append(g)
panel = pd.concat(panel).merge(common, left_on="date", right_index=True)
panel["pm_3day"] = panel[["pm_today", "pm_yday", "pm_d2"]].mean(axis=1)
panel["gu_vs_seoul"] = panel["pm_today"] - panel["seoul_today"]
tmr = panel["date"] + pd.Timedelta(days=1)
panel["month"] = tmr.dt.month; panel["dow_tmr"] = tmr.dt.dayofweek
doy = tmr.dt.dayofyear; panel["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); panel["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
panel["target"] = target.stack().reindex(pd.MultiIndex.from_arrays([panel["date"], panel["gu"]])).values
panel = panel[panel["date"] < "2025-12-31"].reset_index(drop=True)
panel.to_parquet(f"{D}/daily_panel.parquet", index=False)
print("panel", panel.shape, panel["target"].isna().mean().round(4))

# ---------- 딥러닝 시퀀스: d 16시까지 72시간 ----------
feat_h = pd.concat([pm25.add_prefix("pm25_"), pm10_gu.mean(axis=1).rename("pm10"), other.drop(columns="pm10"),
                    W[[c for c in W.columns if not c.endswith("_cloud")]]], axis=1)
feat_h["hour_sin"] = np.sin(2 * np.pi * feat_h.index.hour / 24); feat_h["hour_cos"] = np.cos(2 * np.pi * feat_h.index.hour / 24)
X_h = feat_h.values.astype("float32")
idx = {t: i for i, t in enumerate(hours)}
ds = [d for d in days if d < pd.Timestamp("2025-12-31")]
seq = np.stack([X_h[idx[d + pd.Timedelta(hours=16)] - 71: idx[d + pd.Timedelta(hours=16)] + 1] for d in ds])
tmr_cols = [c for c in common.columns if c.startswith("tmr_")]
cal = np.stack([np.sin(2*np.pi*(d+pd.Timedelta(days=1)).dayofyear/365.25) for d in ds]), np.stack([np.cos(2*np.pi*(d+pd.Timedelta(days=1)).dayofyear/365.25) for d in ds])
dow = np.eye(7)[[(d + pd.Timedelta(days=1)).dayofweek for d in ds]]
static = np.column_stack([cal[0], cal[1], dow]).astype("float32")
tmrw = common.loc[ds, tmr_cols].values.astype("float32")
y = target.loc[ds, GU].values.astype("float32")
np.savez_compressed(f"{D}/seq.npz", X=seq, static=static, tmr=tmrw, y=y, dates=np.array([str(d.date()) for d in ds]),
                    feat=np.array(feat_h.columns), gu=np.array(GU), tmr_cols=np.array(tmr_cols))
print("seq", seq.shape, static.shape, tmrw.shape, y.shape, np.isnan(y).mean().round(4))
