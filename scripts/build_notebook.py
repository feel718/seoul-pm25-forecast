"""분석 노트북(pm25_forecast.ipynb)을 만든다.
실행(프로젝트 폴더에서): python scripts/build_notebook.py && jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=-1 pm25_forecast.ipynb
사전 준비: scripts/collect_air.py, scripts/collect_weather.py → scripts/build_dataset.py
"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 내일 서울 초미세먼지, 오늘 오후 5시에 맞힐 수 있을까
머신러닝(LightGBM)과 딥러닝(LSTM·1D-CNN)으로 서울 25개 구의 내일 하루 평균 PM2.5를 예측해 봤습니다.

계기는 단순했습니다. 겨울만 되면 "내일 미세먼지 나쁨" 예보를 보고 마스크를 챙기는데, 이 예보가 얼마나 어려운 문제인지 직접 해 보고 싶었습니다.
마침 2025년 12월부터 7차 미세먼지 계절관리제가 시작됐고, 국립환경과학원은 올겨울 농도가 작년보다 높을 확률을 50%로 봤습니다.
서울시 자료로는 최근 3년 고농도(50㎍/㎥ 초과) 날의 83%가 12~3월에 몰려 있습니다.

같이 확인하고 싶었던 건 "딥러닝이 정말 더 잘하나?"였습니다. 시간별 원자료를 그대로 넣는 LSTM과, 사람이 변수를 손으로 만든 LightGBM을 같은 조건에서 붙여 봤습니다.

순서: 데이터 → 문제 정의 → 기준선 → LightGBM → 딥러닝 → 앙상블 → '나쁨' 맞히기 → 내일 날씨를 알면? → 무엇을 보고 예측하나(SHAP) → 어디서 틀리나 → 정리
""")
code("""
import os, json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import lightgbm as lgb, shap, torch, torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY, LGRAY = '#191919', '#666666', '#9c9c9c', '#d4d4d4'
# 색은 끝까지 고정: 조건 A(오늘까지 관측만) = 파랑, 조건 B(내일 날씨까지 안다고 가정) = 주황, 실제값 = 검정
CA, CB = '#257de0', '#f47230'
ROOT = '../' if os.path.exists('../figures') else ''
FIG, DATA, OUT = ROOT + 'figures/', ROOT + 'data/', ROOT + 'portfolio_data/'
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
def save(fig, name): fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
ST = {}
torch.set_num_threads(4)
""")

md("""
## 1. 데이터
| 자료 | 출처 | 쓴 것 |
|---|---|---|
| 서울시 기간별 시간평균 대기환경 정보 (OA-2221) | 서울 열린데이터광장 | 25개 구 측정소, 2021~2025 시간별 PM2.5·PM10·오존·NO2·CO·SO2 (약 110만 행) |
| 지상(ASOS) 시간자료 (15057210) | 기상청, 공공데이터포털 | 서울·인천·수원·백령도 기온·습도·바람·기압·이슬점·시정·강수 |

백령도를 넣은 이유: 겨울철 서풍이 불 때 국외에서 들어오는 오염은 서해를 먼저 지납니다. 서해 한가운데 있는 백령도의 시정(가시거리)과 바람이 '상류 신호' 역할을 할 수 있을 거라고 봤습니다.

수집 중에 한 번 꼬였던 부분: 2021~2024년 파일은 UTF-8인데 2025년 파일만 cp949라서, 처음엔 구 이름이 50개(깨진 이름 25개 + 정상 25개)로 나왔습니다. `collect_air.py`에서 연도마다 인코딩을 따로 판별하도록 고쳤습니다.
""")
code("""
air = pd.read_parquet(DATA + 'air_hourly.parquet')
print(air.shape, air.gu.nunique(), '개 구', air.time.min(), '~', air.time.max())
print('PM2.5 결측 비율', round(air.pm25.isna().mean() * 100, 1), '%')
seoul = air.groupby('time').pm25.mean()
daily = seoul.resample('D').mean()
ST['n_rows'] = len(air); ST['yearly_mean'] = daily.groupby(daily.index.year).mean().round(1).to_dict()
grade = pd.cut(daily, [-1, 15, 35, 75, 999], labels=['좋음', '보통', '나쁨', '매우나쁨'])
pd.crosstab(daily.index.year, grade)
""")
md("""
연평균은 17~20㎍/㎥ 사이에서 크게 움직이지 않습니다. 대신 계절 차이가 큽니다. 아래 왼쪽 그림처럼 겨울~봄에 높고 여름에 낮고,
오른쪽처럼 '나쁨' 이상인 날은 거의 12~3월에 몰려 있습니다. 예측이 정말 필요한 건 이 겨울철 고농도 날입니다.
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})
mon = daily.groupby([daily.index.year, daily.index.month]).mean().unstack(0)
shade = ['#c6dcf7', '#9cc2f0', '#6aa3e8', '#3d85de', '#0f3f80']
for i, y in enumerate(mon.columns):
    ax[0].plot(mon.index, mon[y], color=shade[i], lw=2.4 if y == 2025 else 1.6, marker='o', ms=4)
    ax[0].annotate(str(y), (12, mon[y].iloc[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK2)
ax[0].set_xticks(range(1, 13)); ax[0].set_xticklabels([f'{m}월' for m in range(1, 13)])
ax[0].set_ylabel('서울 월평균 PM2.5 (㎍/㎥)'); ax[0].set_title('월별 평균: 겨울~봄에 높고 여름에 낮다')
bad = (daily >= 36).groupby(daily.index.month).sum()
ax[1].bar(bad.index, bad.values, color=CA, width=.7)
for m, v in bad.items():
    if v: ax[1].text(m, v + .5, int(v), ha='center', fontsize=9, color=INK2)
ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels([f'{m}' for m in range(1, 13)]); ax[1].set_xlabel('월')
ax[1].set_title("'나쁨' 이상(36㎍/㎥+) 날 수, 2021~2025 합계")
plt.tight_layout(); save(fig, 'fig1_overview.png'); plt.show()
ST['bad_days_total'] = int((daily >= 36).sum()); ST['bad_days_winter_share'] = float(bad[[12, 1, 2, 3]].sum() / bad.sum())
print(ST['bad_days_total'], '일 중 12~3월', round(ST['bad_days_winter_share'] * 100), '%')
""")

md("""
## 2. 문제를 어떻게 정의했나
실제 예보처럼 쓰려면 "언제, 무엇을 알고, 무엇을 맞히는지"를 먼저 정해야 했습니다.

- **예측 시점**: 매일 17시. 국가 대기질 예보가 나오는 시각에 맞췄습니다. 입력은 그날 16시 측정값까지만 씁니다.
- **맞힐 값**: 내일 0~23시 하루 평균 PM2.5, 25개 구 각각 (유효 측정 18시간 미만인 날은 뺌)
- **나눈 방법**: 학습 2021~2023, 검증 2024(조기 종료·튜닝용), 시험 2025. 시간 순서대로 잘라서 미래 정보가 섞이지 않게 했습니다.
- **두 가지 조건**
  - A. 오늘 오후 5시까지 관측한 것만 — 실제로 가능한 조건
  - B. A + 내일의 실제 날씨 — '기상 예보가 완벽하다면'을 가정한 상한선. 실제 예보엔 오차가 있으니 B는 현실보다 낙관적입니다.

`build_dataset.py`가 두 가지 형태로 데이터를 만듭니다.
- 패널(머신러닝용): 구 × 날짜 한 행. 오늘 평균·16시 값·12~16시 평균·어제·그제, 서울 평균, 서쪽 구 평균, 다른 오염물질, 4개 지점 바람(동서·남북 성분)·습도·시정·기압 변화, 날짜 정보 등 80여 개
- 시퀀스(딥러닝용): 직전 72시간 × 68개 시간별 값(25개 구 PM2.5 + 오염물질 + 4개 지점 날씨). 변수를 따로 만들지 않고 원자료를 그대로 넣습니다.
""")
code("""
p = pd.read_parquet(DATA + 'daily_panel.parquet').dropna(subset=['target']).reset_index(drop=True)
p['gu'] = p['gu'].astype('category')
yr = p.date.dt.year
TR, VA, TE = (yr <= 2023).values, (yr == 2024).values, (yr == 2025).values
tr, va, te = p[TR], p[VA], p[TE]
TMR = [c for c in p.columns if c.startswith('tmr_')]
FA = [c for c in p.columns if c not in TMR + ['date', 'target']]
FB = FA + TMR
print('패널', p.shape, '/ 학습', len(tr), '검증', len(va), '시험', len(te))
print('조건 A 변수', len(FA), '개, 조건 B 변수', len(FB), '개')
z = np.load(DATA + 'seq.npz', allow_pickle=True)
X, S, T, Y, sdates, GU = z['X'], z['static'], z['tmr'], z['Y'] if 'Y' in z else z['y'], z['dates'], list(z['gu'])
print('시퀀스', X.shape)
""")

md("""
## 3. 기준선부터
모델이 의미 있으려면 아주 단순한 방법보다 나아야 합니다. 세 가지를 깔았습니다.
1. **오늘 그대로**: 내일 평균 = 오늘 0~16시 평균. 미세먼지는 하루 이틀 이어지는 경향이 있어서 생각보다 강한 기준선입니다.
2. **기후값**: 학습 기간의 같은 구·같은 달 평균
3. **선형회귀(Ridge)**: 패널 변수 그대로, 로그 변환한 값으로 학습

평가는 MAE(평균 절대 오차, ㎍/㎥)를 주로 보고 RMSE도 같이 적었습니다.
""")
code("""
def mae(a, b): return float(np.nanmean(np.abs(np.asarray(a) - np.asarray(b))))
def rmse(a, b): return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))
pred = pd.DataFrame({'date': te.date.values, 'gu': te.gu.astype(str).values, 'y': te.target.values})
pred['오늘 그대로'] = te.pm_today.values
clim = tr.groupby(['gu', 'month'], observed=True).target.mean()
pred['기후값'] = te.set_index(['gu', 'month']).index.map(clim).values
for cond, F in [('A', FA), ('B', FB)]:
    Fn = [c for c in F if c != 'gu']
    sc = StandardScaler().fit(tr[Fn]); r = Ridge(1.0).fit(sc.transform(tr[Fn]), np.log1p(tr.target))
    pred[f'선형회귀_{cond}'] = np.expm1(r.predict(sc.transform(te[Fn])))
for c in ['오늘 그대로', '기후값', '선형회귀_A']:
    print(f'{c:8s} MAE {mae(pred[c], pred.y):.2f}  RMSE {rmse(pred[c], pred.y):.2f}')
""")

md("""
## 4. 머신러닝: LightGBM
목적함수는 L2, L1, Huber, 로그 변환 L2를 검증 기간(2024)에 비교해 봤는데 큰 차이가 없어서 가장 무난했던 L2로 갔습니다.
트리 개수는 검증 MAE 기준 조기 종료로 정했고, 무작위성이 결과를 흔들지 않게 시드 5개를 평균냈습니다.
""")
code("""
def fit_lgb(F, seed):
    m = lgb.LGBMRegressor(objective='l2', n_estimators=4000, learning_rate=0.02, num_leaves=31, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=seed, verbose=-1)
    m.fit(tr[F], tr.target, eval_X=(va[F],), eval_y=(va.target,), eval_metric='l1',
          callbacks=[lgb.early_stopping(200, verbose=False)])
    return m
LGB = {}
for cond, F in [('A', FA), ('B', FB)]:
    ms = [fit_lgb(F, s) for s in range(5)]; LGB[cond] = ms
    pred[f'LightGBM_{cond}'] = np.mean([m.predict(te[F]) for m in ms], 0)
    print(cond, '트리 수', [m.best_iteration_ for m in ms], 'MAE', round(mae(pred[f'LightGBM_{cond}'], pred.y), 2))
ST['mae_persist'] = mae(pred['오늘 그대로'], pred.y); ST['mae_lgb_A'] = mae(pred['LightGBM_A'], pred.y)
ST['H1_improve'] = 1 - ST['mae_lgb_A'] / ST['mae_persist']
print(f"H1: '오늘 그대로' 대비 오차 {ST['H1_improve']*100:.0f}% 감소")
""")

md("""
## 5. 딥러닝: LSTM과 1D-CNN
딥러닝 쪽은 일부러 변수를 만들지 않았습니다. 직전 72시간의 시간별 원자료(25개 구 PM2.5, 서울 평균 오염물질, 4개 지점 날씨, 시각)를 그대로 넣고,
내일 요일·계절 정보만 옆에 붙였습니다. 출력은 25개 구를 한 번에 예측합니다.

- **LSTM**: 2층, 은닉 64. 마지막 시점의 상태를 받아 완전연결층 2개로 25개 값을 냅니다.
- **1D-CNN**: 팽창(dilated) 합성곱 3층으로 72시간을 훑고, 마지막 시점 값과 전체 평균을 같이 씁니다.
- 손실은 Huber(고농도 날의 큰 오차에 덜 휘둘리게), AdamW, 배치 32, 검증 MAE가 20에폭 동안 안 좋아지면 멈춤
- 학습 데이터가 날짜 기준 1,090일 정도라 딥러닝에겐 작은 편입니다. 그래서 시드 5개를 평균냈습니다.

조건 B에서는 내일 날씨 요약값 17개를 완전연결층 입력에 더했습니다.
""")
code("""
yrs = np.array([int(d[:4]) for d in sdates]); str_, sva, ste = yrs <= 2023, yrs == 2024, yrs == 2025
mu = X[str_].reshape(-1, X.shape[2]).mean(0); sd = X[str_].reshape(-1, X.shape[2]).std(0) + 1e-6
Xn = ((X - mu) / sd).astype('float32')
Tn = ((T - T[str_].mean(0)) / (T[str_].std(0) + 1e-6)).astype('float32')
ym, ys = np.nanmean(Y[str_]), np.nanstd(Y[str_]); Yn = ((Y - ym) / ys).astype('float32')

class LSTMNet(nn.Module):
    def __init__(s, nf, ns, nt, use_tmr, h=64):
        super().__init__(); s.use = use_tmr
        s.rnn = nn.LSTM(nf, h, num_layers=2, batch_first=True, dropout=0.2)
        s.head = nn.Sequential(nn.Linear(h + ns + nt * use_tmr, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 25))
    def forward(s, x, st, tm):
        o, _ = s.rnn(x)
        return s.head(torch.cat([o[:, -1], st] + ([tm] if s.use else []), 1))
class CNNNet(nn.Module):
    def __init__(s, nf, ns, nt, use_tmr, h=64):
        super().__init__(); s.use = use_tmr
        s.conv = nn.Sequential(nn.Conv1d(nf, h, 5, padding=2), nn.ReLU(),
                               nn.Conv1d(h, h, 5, padding=4, dilation=2), nn.ReLU(),
                               nn.Conv1d(h, h, 5, padding=8, dilation=4), nn.ReLU())
        s.head = nn.Sequential(nn.Linear(2 * h + ns + nt * use_tmr, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 25))
    def forward(s, x, st, tm):
        c = s.conv(x.transpose(1, 2))
        return s.head(torch.cat([c[:, :, -1], c.mean(2), st] + ([tm] if s.use else []), 1))

def predict(m, idx):
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Xn[idx]), torch.tensor(S[idx]), torch.tensor(Tn[idx])).numpy() * ys + ym
def train(Net, use_tmr, seed, max_ep=150, patience=20):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net(X.shape[2], S.shape[1], T.shape[1], use_tmr)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    xs, ss, ts, yy = (torch.tensor(a[str_]) for a in (Xn, S, Tn, Yn))
    best, state, wait, hist = 1e9, None, 0, []
    for ep in range(max_ep):
        m.train(); perm = torch.randperm(len(xs))
        for b in range(0, len(perm), 32):
            i = perm[b:b + 32]; out = m(xs[i], ss[i], ts[i]); ok = ~torch.isnan(yy[i])
            loss = nn.functional.huber_loss(out[ok], yy[i][ok], delta=1.0)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = mae(predict(m, sva), Y[sva]); hist.append(v)
        if v < best: best, state, wait = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    m.load_state_dict(state); return m, hist

DL, HIST = {}, {}
for name, Net in [('LSTM', LSTMNet), ('1D-CNN', CNNNet)]:
    for cond in ['A', 'B']:
        t0 = time.time(); outs = []
        for seed in range(5):
            m, h = train(Net, cond == 'B', seed); outs.append(predict(m, ste)); HIST[(name, cond, seed)] = h
        DL[(name, cond)] = np.mean(outs, 0)
        print(f'{name:6s} {cond}  시험 MAE {mae(DL[(name, cond)], Y[ste]):.2f}  (시드별 {[round(mae(o, Y[ste]), 2) for o in outs]})  {time.time()-t0:.0f}초')
""")
code("""
# 딥러닝 출력(날짜 × 25개 구)을 패널 순서(날짜, 구)에 맞춰 붙인다
long_idx = pd.MultiIndex.from_arrays([pd.to_datetime(pred.date), pred.gu])
for (name, cond), arr in DL.items():
    df = pd.DataFrame(arr, index=pd.to_datetime(sdates[ste]), columns=GU).stack()
    pred[f'{name}_{cond}'] = df.reindex(long_idx).values
for cond in ['A', 'B']:
    pred[f'앙상블_{cond}'] = pred[[f'LightGBM_{cond}', f'LSTM_{cond}', f'1D-CNN_{cond}']].mean(axis=1)
# 농도는 음수가 될 수 없으니 0 아래로 내려간 예측은 0으로 자른다 (깨끗한 날 몇 건)
num = [c for c in pred.columns if c not in ['date', 'gu', 'y']]
print('0 미만 예측 건수', int((pred[num] < 0).sum().sum())); pred[num] = pred[num].clip(lower=0)
print('결측', pred.isna().sum().sum())
""")

md("""
## 6. 결과 비교
""")
code("""
models = ['오늘 그대로', '기후값', '선형회귀', 'LightGBM', 'LSTM', '1D-CNN', '앙상블']
rows = []
for m in models:
    for cond in ['A', 'B']:
        col = m if m in ['오늘 그대로', '기후값'] else f'{m}_{cond}'
        if m in ['오늘 그대로', '기후값'] and cond == 'B': continue
        rows.append(dict(모델=m, 조건=cond, MAE=mae(pred[col], pred.y), RMSE=rmse(pred[col], pred.y)))
met = pd.DataFrame(rows); met.to_csv(OUT + 'metrics.csv', index=False, encoding='utf-8-sig')
ST['metrics'] = met.round(3).to_dict('records')
met.pivot(index='모델', columns='조건', values='MAE').reindex(models).round(2)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), sharex=True)
for k, cond in enumerate(['A', 'B']):
    d = met[met.조건 == cond].set_index('모델').reindex(models).dropna()
    d = d.iloc[::-1]
    best = d.MAE.idxmin()
    colors = [(CA if cond == 'A' else CB) if i == best else LGRAY for i in d.index]
    ax[k].barh(d.index, d.MAE, color=colors, height=.62)
    for i, (n, v) in enumerate(d.MAE.items()):
        ax[k].text(v + .08, i, f'{v:.2f}', va='center', fontsize=9.5, color=INK if n == best else INK2,
                   fontweight='bold' if n == best else 'normal')
    ax[k].set_title(['A. 오늘 17시까지 관측만 (실제 조건)', 'B. 내일 날씨까지 안다고 가정 (상한선)'][k])
    ax[k].grid(axis='y', visible=False)
ax[0].set_xlabel('시험 기간(2025) MAE, ㎍/㎥  (낮을수록 좋음)'); ax[1].set_xlabel('시험 기간(2025) MAE, ㎍/㎥')
plt.tight_layout(); save(fig, 'fig2_metrics.png'); plt.show()
g = lambda m, c: float(met[(met.모델 == m) & (met.조건 == c)].MAE.iloc[0])
for c in ['A', 'B']:
    ST[f'mae_{c}'] = {m: g(m, c) for m in models if not (c == 'B' and m in ['오늘 그대로', '기후값'])}
ST['H2'] = {c: g('LSTM', c) < g('LightGBM', c) for c in 'AB'}
ST['H3'] = {c: g('앙상블', c) < min(g('LightGBM', c), g('LSTM', c), g('1D-CNN', c)) for c in 'AB'}
print('H2 (LSTM < LightGBM):', ST['H2']); print('H3 (앙상블이 가장 좋음):', ST['H3'])
""")
md("""
읽은 것:
- 단순한 '오늘 그대로'도 기후값보다는 낫습니다. 미세먼지가 하루 이틀 이어진다는 뜻입니다.
- LightGBM은 기준선보다 확실히 낫습니다(H1). 다만 선형회귀와의 차이는 생각보다 작았습니다. 변수를 잘 만들어 두면 선형 모델도 꽤 따라옵니다.
- LSTM·1D-CNN은 변수 하나 안 만들고 원자료만 넣었는데 LightGBM에 근접했습니다. 하지만 이기지는 못했습니다(H2 기각). 학습 날짜가 1,000일 남짓이라 딥러닝이 힘을 쓰기엔 데이터가 작다고 봅니다.
- 셋을 평균낸 앙상블이 두 조건 모두에서 가장 좋았습니다(H3). 트리 모델과 순환·합성곱 모델이 틀리는 방식이 서로 달라서 평균내면 오차가 상쇄됩니다.
- 내일 날씨를 알면(B) 오차가 3분의 1 넘게 줄어듭니다. 미세먼지 예보의 상당 부분이 결국 기상 예보 문제라는 뜻입니다.
""")

md("""
## 7. 숫자 말고 실제 날짜로 보기
2025년 서울 평균(25개 구 예측의 평균)을 실제값과 겹쳐 봤습니다. 위는 1년 전체, 아래는 고농도가 몰린 1~3월만 확대했습니다.
""")
code("""
sp = pred.groupby('date')[['y', '앙상블_A', '앙상블_B']].mean()
sp.index = pd.to_datetime(sp.index) + pd.Timedelta(days=1)   # 예측 대상 날짜(내일)로 표시
sp.to_csv(OUT + 'seoul_daily_2025.csv', encoding='utf-8-sig')
fig, ax = plt.subplots(2, 1, figsize=(13, 7.4), gridspec_kw={'height_ratios': [1, 1.1]})
for k, (a, b) in enumerate([(sp.index.min(), sp.index.max()), (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-03-31'))]):
    s = sp.loc[a:b]
    ax[k].axhspan(36, max(80, s.y.max() + 5), color='#fbe3d6', alpha=.45, lw=0)
    ax[k].plot(s.index, s.y, color=INK, lw=1.6, label='실제')
    ax[k].plot(s.index, s['앙상블_A'], color=CA, lw=2, label='예측 A (오늘까지 관측)')
    ax[k].plot(s.index, s['앙상블_B'], color=CB, lw=2, label='예측 B (내일 날씨 안다고 가정)')
    ax[k].set_ylim(0, max(80, s.y.max() + 5)); ax[k].set_ylabel('PM2.5 (㎍/㎥)')
    ax[k].text(s.index[-1], 37.5, "나쁨(36+) ", fontsize=9, color=INK2, ha='right')
ax[0].set_title('2025년 서울 하루 평균 초미세먼지: 실제 vs 예측'); ax[0].legend(loc='upper center', ncol=3)
ax[1].set_title('1~3월 확대: A는 고농도 날을 낮게 잡고, 오르기 시작하는 날엔 한발 늦다')
plt.tight_layout(); save(fig, 'fig3_actual_vs_pred.png'); plt.show()
""")
md("""
그림에서 가장 눈에 띄는 건 조건 A(파랑)가 **고농도 날의 꼭대기를 한참 낮게 잡고, 농도가 오르기 시작하는 날엔 한발 늦게 따라간다**는 점입니다(1월 20일 전후, 3월 초).
오늘 공기가 깨끗하면 모델도 내일을 낮게 잡는데, 밤사이 바람이 바뀌어 오염이 밀려들어오면 오늘 데이터만으론 알 길이 없습니다.
내일 날씨를 아는 B(주황)는 이 첫날을 훨씬 잘 잡습니다.
""")

md("""
## 8. '나쁨'을 맞히는 능력
시민 입장에선 13 vs 15보다 "내일 나쁨이냐"가 중요합니다. 예측값을 등급으로 바꿔서 봤습니다.
- **재현율**: 실제로 나쁨 이상(36+)이었던 구·날 중 예측도 나쁨 이상이라고 한 비율 (놓치지 않는 능력)
- **정밀도**: 나쁨 이상이라고 예측한 것 중 실제로 그랬던 비율 (헛경보가 적은 능력)
- **4등급 정확도**: 좋음·보통·나쁨·매우나쁨이 맞은 비율
""")
code("""
cut = lambda v: pd.cut(v, [-np.inf, 15, 35, 75, np.inf], labels=[0, 1, 2, 3]).astype(int)
def grade_scores(col, thr=36):
    yp, yt = pred[col].values >= thr, pred.y.values >= thr
    return dict(재현율=(yp & yt).sum() / yt.sum(), 정밀도=(yp & yt).sum() / max(yp.sum(), 1),
                등급정확도=(cut(pred[col]) == cut(pred.y)).mean())
gs = []
for m in ['오늘 그대로', '선형회귀_A', 'LightGBM_A', 'LSTM_A', '1D-CNN_A', '앙상블_A', 'LightGBM_B', 'LSTM_B', '앙상블_B']:
    gs.append(dict(모델=m, **grade_scores(m)))
gs = pd.DataFrame(gs).set_index('모델'); gs.to_csv(OUT + 'grade_scores.csv', encoding='utf-8-sig')
ST['n_bad_test'] = int((pred.y >= 36).sum()); ST['grade'] = gs.round(3).to_dict('index')
gs.round(3)
""")
md("""
재미있는 건 '오늘 그대로'의 재현율(48%)이 머신러닝·딥러닝보다 높다는 점입니다. 오늘 나빴으면 내일도 나쁘다고 우기니 많이 잡긴 하는데, 헛경보도 그만큼 많습니다(정밀도 43%).
모델들은 정밀도가 70% 이상으로 올라가는 대신 놓치는 날이 많습니다.

여기서 문제가 하나 더 보였습니다. 회귀 모델은 평균 오차를 줄이도록 학습되니 극단값을 가운데로 당기는 버릇이 있습니다.
그래서 36을 그대로 기준으로 쓰면 '나쁨'을 너무 보수적으로 예측합니다. 검증 기간(2024)에서 재현율과 정밀도가 균형을 이루는
경보 기준값을 따로 정하고(시험 기간은 안 봄), 그 기준을 2025년에 적용해 봤습니다. 실제 예보관도 비슷한 보정을 합니다.
""")
code("""
# 검증 기간 예측을 다시 만들어 경보 기준값(F1 최대)을 고른다
vp = pd.DataFrame({'y': va.target.values})
for cond, F in [('A', FA), ('B', FB)]:
    vp[f'LightGBM_{cond}'] = np.mean([m.predict(va[F]) for m in LGB[cond]], 0)
def best_thr(yhat, yt):
    best = (0, 36)
    for t in np.arange(24, 40, .5):
        yp = yhat >= t; tp = (yp & yt).sum(); f1 = 2 * tp / max(yp.sum() + yt.sum(), 1)
        if f1 > best[0]: best = (f1, t)
    return best[1]
thr = {c: best_thr(vp[f'LightGBM_{c}'].values, vp.y.values >= 36) for c in 'AB'}
print('검증 기간에서 고른 경보 기준값', thr)
adj = pd.DataFrame({f'{m} (기준 {thr[m[-1]]})': grade_scores(m, thr[m[-1]]) for m in ['LightGBM_A', '앙상블_A', 'LightGBM_B', '앙상블_B']}).T
ST['thr'] = thr; ST['grade_adj'] = adj.round(3).to_dict('index')
ST['H4_recall_gain'] = float(adj.iloc[3]['재현율'] - adj.iloc[1]['재현율'])
adj.round(3)
""")
code("""
fig, ax = plt.subplots(figsize=(10, 4.2))
lab = ['36 그대로', '검증으로 보정한 기준']
vals = {'A': [gs.loc['앙상블_A'], adj.iloc[1]], 'B': [gs.loc['앙상블_B'], adj.iloc[3]]}
x = np.arange(4); w = .38
for k, (cond, col) in enumerate([('A', CA), ('B', CB)]):
    v = [vals[cond][0]['재현율'], vals[cond][1]['재현율'], vals[cond][0]['정밀도'], vals[cond][1]['정밀도']]
    bars = ax.bar(x + (k - .5) * w, v, w * .92, color=col, label=['A. 오늘까지 관측', 'B. 내일 날씨까지'][k])
    for xi, vi in zip(x + (k - .5) * w, v): ax.text(xi, vi + .015, f'{vi*100:.0f}%', ha='center', fontsize=9, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(['재현율\\n(36 그대로)', '재현율\\n(보정 기준)', '정밀도\\n(36 그대로)', '정밀도\\n(보정 기준)'])
ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
ax.set_title("'나쁨' 이상 날 잡기 (앙상블, 2025년 구×날짜)"); ax.legend(loc='upper right')
plt.tight_layout(); save(fig, 'fig4_bad_days.png'); plt.show()
""")

md("""
## 9. 모델은 무엇을 보고 예측하나 (SHAP)
LightGBM(조건 A, 시드 0)에 SHAP을 적용했습니다. 전체 시험 기간과, 실제로 나쁨 이상이었던 날만 따로 봤습니다.
H5는 '고농도 예측에 백령도·서풍 같은 상류 신호가 상위 10위 안에 들어온다'였습니다.
""")
code("""
NAME = {'pm_today': '오늘 평균(해당 구)', 'pm_16h': '16시 값(해당 구)', 'pm_12_16h': '12~16시 평균(해당 구)', 'pm_yday': '어제 평균',
        'pm_d2': '그제 평균', 'pm_3day': '최근 3일 평균', 'gu_vs_seoul': '해당 구 - 서울 평균(오늘)', 'pm_max_today': '오늘 최고', 'seoul_today': '오늘 서울 평균', 'seoul_16h': '16시 서울 평균',
        'seoul_trend_6h': '서울 최근 6시간 변화', 'west_today': '서쪽 5개 구 오늘 평균', 'seoul_pm10_today': '오늘 PM10', 'seoul_co_today': '오늘 CO',
        'seoul_no2_today': '오늘 NO2', 'seoul_o3_today': '오늘 오존', 'seoul_so2_today': '오늘 SO2', 'pm25_pm10_ratio': 'PM2.5/PM10 비율',
        'doy_sin': '계절(sin)', 'doy_cos': '계절(cos)', 'month': '월', 'dow_tmr': '내일 요일', 'gu': '자치구',
        'seoul_pressure_chg24': '서울 기압 24시간 변화', 'seoul_temp_chg24': '서울 기온 24시간 변화', 'seoul_temp_16h': '서울 기온',
        'seoul_pressure_16h': '서울 기압', 'by_u_mean_today': '백령도 동서바람(오늘 평균)', 'by_v_mean_today': '백령도 남북바람(오늘 평균)'}
ST_KO = {'seoul': '서울', 'incheon': '인천', 'baengnyeong': '백령도', 'suwon': '수원'}
V_KO = {'u_16h': '동서바람(16시, +서풍)', 'v_16h': '남북바람(16시, +남풍)', 'wind_speed_16h': '풍속(16시)', 'humid_16h': '습도(16시)',
        'visibility_16h': '시정(16시)', 'dpd_16h': '기온-이슬점 차(16시)', 'vis_mean_today': '시정(오늘 평균)', 'rain_today': '강수(오늘)'}
def ko(c):
    if c in NAME: return NAME[c]
    for s, k in ST_KO.items():
        if c.startswith(s + '_') and c[len(s) + 1:] in V_KO: return f'{k} {V_KO[c[len(s)+1:]]}'
    return c
m0 = LGB['A'][0]
ex = shap.TreeExplainer(m0)
sv = ex.shap_values(te[FA])
imp_all = pd.Series(np.abs(sv).mean(0), index=FA)
hi = (te.target >= 36).values
imp_hi = pd.Series(np.abs(sv[hi]).mean(0), index=FA)
imp = pd.DataFrame({'전체': imp_all, '나쁨 이상 날': imp_hi}).sort_values('나쁨 이상 날', ascending=False)
imp.index = [ko(c) for c in imp.index]
imp.round(3).to_csv(OUT + 'shap_importance.csv', encoding='utf-8-sig')
top_hi = list(imp.index[:10]); ST['shap_top10_bad'] = top_hi
ST['H5'] = any(('백령도' in c) or ('동서바람' in c) for c in top_hi)
print('나쁨 이상 날 상위 10:', top_hi); print('H5:', ST['H5'])
imp.head(15).round(2)
""")
code("""
top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 6))
yy = np.arange(len(top))
ax.barh(yy + .2, top['전체'], .38, color=LGRAY, label='시험 기간 전체')
ax.barh(yy - .2, top['나쁨 이상 날'], .38, color=CA, label="실제 '나쁨' 이상 날")
ax.set_yticks(yy); ax.set_yticklabels(top.index); ax.grid(axis='y', visible=False)
ax.set_xlabel('평균 |SHAP| (예측값을 몇 ㎍/㎥ 움직였나)'); ax.legend(loc='lower right')
ax.set_title('LightGBM(조건 A)이 많이 본 변수 15개')
plt.tight_layout(); save(fig, 'fig5_shap.png'); plt.show()
""")
code("""
# 바람과 시정이 예측을 어느 방향으로 움직이나
pairs = [('baengnyeong_vis_mean_today', '백령도 시정(오늘 평균, 10m 단위)'), ('seoul_u_16h', '서울 동서바람 16시 (m/s, +서풍)'),
         ('baengnyeong_v_16h', '백령도 남북바람 16시 (m/s, +남풍)')]
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
rng = np.random.default_rng(0); smp = rng.choice(len(te), 6000, replace=False)
for k, (c, lab) in enumerate(pairs):
    j = FA.index(c); xv = te[c].values[smp]; s = sv[smp, j]
    ax[k].scatter(xv, s, s=6, alpha=.25, color=CA, lw=0)
    q = pd.Series(s).groupby(pd.qcut(xv, 20, duplicates='drop')).mean()
    ax[k].plot([iv.mid for iv in q.index], q.values, color=INK, lw=2)
    ax[k].axhline(0, color=GRAY, lw=1); ax[k].set_xlabel(lab)
ax[0].set_ylabel('SHAP (㎍/㎥)'); ax[0].set_title('변수 값에 따른 예측 영향')
plt.tight_layout(); save(fig, 'fig6_shap_dependence.png'); plt.show()
""")
md("""
- 상위권은 대부분 '오늘·최근 농도'입니다. 결국 이 모델의 뼈대는 "지금 높으면 내일도 높다"입니다.
- 그다음이 날씨인데, 의외로 가장 큰 날씨 변수는 백령도의 **남북 바람**이었습니다. 백령도에 초속 5m 넘는 북풍이 불면 내일 서울 예측을 2~4㎍/㎥, 많게는 10㎍/㎥까지 끌어내립니다.
  겨울에 찬 대륙 고기압이 내려오면서 북서풍이 세게 불면 공기가 싹 씻겨 나가는, 흔히 말하는 '삼한사미'의 '삼한' 쪽입니다. 이게 고농도가 끝나는 날을 맞히는 데 쓰입니다.
- 백령도 시정이 10km 아래로 떨어지면(서해 쪽 공기가 이미 탁하면) 예측이 1㎍/㎥ 남짓 올라갑니다. 서울에 동풍이 불면 내려가고 서풍이면 조금 올라갑니다.
  효과 크기는 작지만 방향은 상식과 같아서, 모델이 엉뚱한 걸 보고 있지는 않다는 확인은 됐습니다.
- 그래서 H5는 채택입니다. 다만 상류 신호의 쓰임새는 "고농도가 온다"보다 "고농도가 끝난다"를 알려 주는 쪽에 더 가까웠습니다.
""")

md("""
## 10. 어디서 틀리나
""")
code("""
pred['bin'] = pd.cut(pred.y, [0, 15, 25, 35, 50, 75, 999], labels=['~15', '15~25', '25~35', '35~50', '50~75', '75+'])
bias = pred.groupby('bin', observed=True)[['앙상블_A', '앙상블_B']].apply(lambda g: (g - pred.loc[g.index, 'y'].values[:, None]).mean())
cnt = pred.groupby('bin', observed=True).size()
pred['month'] = (pd.to_datetime(pred.date) + pd.Timedelta(days=1)).dt.month
mm = pred.groupby('month').apply(lambda g: pd.Series({'A': mae(g['앙상블_A'], g.y), 'B': mae(g['앙상블_B'], g.y)}))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
x = np.arange(len(bias)); w = .38
ax[0].bar(x - w/2, bias['앙상블_A'], w * .92, color=CA, label='A'); ax[0].bar(x + w/2, bias['앙상블_B'], w * .92, color=CB, label='B')
ax[0].axhline(0, color=GRAY, lw=1)
ax[0].set_xticks(x); ax[0].set_xticklabels([f'{b}\\n({n:,})' for b, n in cnt.items()])
ax[0].set_xlabel('실제 농도 구간 (㎍/㎥, 괄호는 구×날짜 수)'); ax[0].set_ylabel('평균 (예측 - 실제)')
ax[0].set_title('높은 날일수록 낮게 예측한다'); ax[0].legend()
ax[1].plot(mm.index, mm.A, color=CA, marker='o', lw=2, label='A'); ax[1].plot(mm.index, mm.B, color=CB, marker='o', lw=2, label='B')
ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels([f'{m}월' for m in range(1, 13)]); ax[1].set_ylabel('MAE (㎍/㎥)')
ax[1].set_title('월별 오차: 겨울~봄에 크다'); ax[1].legend()
plt.tight_layout(); save(fig, 'fig7_errors.png'); plt.show()
ST['bias_by_bin'] = bias.round(2).to_dict('index'); ST['mae_by_month'] = mm.round(2).to_dict('index')
bias.round(2)
""")
md("""
두 가지가 분명합니다.
1. 실제 농도가 높을수록 예측이 낮게 나옵니다. 75 넘는 날은 조건 A에서 평균 39㎍/㎥, 내일 날씨를 알아도 18㎍/㎥ 모자랍니다. 고농도 날은 1년에 며칠 안 되니 모델이 '평균 쪽'으로 끌려가는 겁니다.
2. 오차는 겨울~봄에 크고 여름엔 작습니다. 여름엔 원래 깨끗해서 맞히기 쉽습니다.

마지막으로 계절관리제 기간(12~3월)만 따로 떼서 봤습니다. 2025년 시험 기간에는 6차(2024.12~2025.3) 뒷부분과 7차(2025.12~) 첫 달이 들어 있습니다.
""")
code("""
pred['tdate'] = pd.to_datetime(pred.date) + pd.Timedelta(days=1)
win = pred[pred.tdate.dt.month.isin([12, 1, 2, 3])]
season = pd.DataFrame({
    '구간': ['계절관리제 기간(12~3월)', '나머지(4~11월)', '2025년 12월(7차 첫 달)'],
    '실제 평균': [win.y.mean(), pred[~pred.index.isin(win.index)].y.mean(), pred[pred.tdate.dt.month == 12].y.mean()],
    'MAE A': [mae(win['앙상블_A'], win.y), mae(pred.loc[~pred.index.isin(win.index), '앙상블_A'], pred.loc[~pred.index.isin(win.index), 'y']),
              mae(pred[pred.tdate.dt.month == 12]['앙상블_A'], pred[pred.tdate.dt.month == 12].y)],
    'MAE B': [mae(win['앙상블_B'], win.y), mae(pred.loc[~pred.index.isin(win.index), '앙상블_B'], pred.loc[~pred.index.isin(win.index), 'y']),
              mae(pred[pred.tdate.dt.month == 12]['앙상블_B'], pred[pred.tdate.dt.month == 12].y)]})
ST['season'] = season.round(2).to_dict('records')
season.round(2)
""")

md("""
## 11. 정리
""")
code("""
H = ST
print(f"H1 LightGBM vs 오늘 그대로: {H['mae_lgb_A']:.2f} vs {H['mae_persist']:.2f} → {H['H1_improve']*100:.0f}% 감소")
print(f"H2 LSTM < LightGBM? A {H['H2']['A']}, B {H['H2']['B']}  (LSTM A {H['mae_A']['LSTM']:.2f}, LightGBM A {H['mae_A']['LightGBM']:.2f})")
print(f"H3 앙상블 최고? A {H['H3']['A']}, B {H['H3']['B']}  (A {H['mae_A']['앙상블']:.2f}, B {H['mae_B']['앙상블']:.2f})")
print(f"H4 나쁨 재현율 A→B (보정 기준): +{H['H4_recall_gain']*100:.0f}%p")
print(f"H5 상류 신호 상위 10 안: {H['H5']}")
def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (np.bool_,)): return bool(o)
    return str(o)
json.dump(ST, open(OUT + 'stats.json', 'w'), ensure_ascii=False, indent=1, default=conv)
""")
md("""
결과 표와 해석은 README에 옮겨 두었습니다. 숫자는 모두 `portfolio_data/stats.json`에서 가져왔습니다.

한계도 적어 둡니다.
- 조건 B의 '내일 날씨'는 실제 관측값입니다. 실제 기상 예보엔 오차가 있으니, 현실의 성능은 A와 B 사이 어딘가입니다.
- 중국·서해 상류의 대기질 자료는 넣지 못했습니다(백령도 날씨로만 대신). 국외 유입이 큰 날을 놓치는 이유 중 하나일 겁니다.
- 학습 기간이 3년이라 딥러닝에겐 짧습니다. 시간 해상도를 살려 '매시간 예측 시점'으로 학습 샘플을 늘리면 결과가 달라질 수 있습니다.
- 측정소 값은 확정 전 자료가 섞여 있을 수 있습니다.
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'pm25_forecast.ipynb')
print('written')
