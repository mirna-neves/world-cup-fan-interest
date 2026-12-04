"""
fan_interest.py  -  Did the 2026 World Cup create lasting soccer fans in North America?
---------------------------------------------------------------------------------------
Fan-interest proxy: daily Wikipedia pageviews (free public Wikimedia API, no key needed).

Design (difference-in-differences):
  * 15 MLS clubs in 2026 World Cup host markets vs 15 clubs in non-host markets
  * Compare year-over-year growth AFTER the tournament (Aug-Nov 2026 vs Aug-Nov 2025)
    with growth BEFORE it (Feb-May 2026 vs Feb-May 2025)
  * Subtract the same change for NFL/NBA/MLB/NHL pages, which removes the general
    decline in Wikipedia traffic
  * Permutation test (10,000 shuffles) for whether host clubs gained more than chance

Run from a notebook, in its own folder (e.g. fan_project):
    %run fan_interest.py
Outputs: pageviews_daily.csv, club_metrics.csv, dashboard/index.html
"""

import json, os, time, html, urllib.request, urllib.parse
import numpy as np
import pandas as pd
import plotly.graph_objects as go

AUTHOR = "Mirna Neves"
START, END = "20230101", "20261130"
WC_START, WC_END = "2026-06-11", "2026-07-19"
PRE  = {"2025": ("2025-02-01", "2025-05-31"), "2026": ("2026-02-01", "2026-05-31")}
POST = {"2025": ("2025-08-01", "2025-11-30"), "2026": ("2026-08-01", "2026-11-30")}
UA = "MirnaNevesPortfolio/1.0 (https://www.mirnaneves.com) fan-interest analysis"

# MLS clubs in 2026 World Cup host markets (US & Canada host cities)
HOST = {
    "Atlanta United": "Atlanta United FC", "New England Revolution": "New England Revolution",
    "FC Dallas": "FC Dallas", "Houston Dynamo": "Houston Dynamo FC",
    "Sporting Kansas City": "Sporting Kansas City", "LA Galaxy": "LA Galaxy",
    "LAFC": "Los Angeles FC", "Inter Miami": "Inter Miami CF",
    "New York City FC": "New York City FC", "New York Red Bulls": "New York Red Bulls",
    "Philadelphia Union": "Philadelphia Union", "San Jose Earthquakes": "San Jose Earthquakes",
    "Seattle Sounders": "Seattle Sounders FC", "Toronto FC": "Toronto FC",
    "Vancouver Whitecaps": "Vancouver Whitecaps FC",
}
NONHOST = {
    "Austin FC": "Austin FC", "Charlotte FC": "Charlotte FC", "Chicago Fire": "Chicago Fire FC",
    "Colorado Rapids": "Colorado Rapids", "Columbus Crew": "Columbus Crew",
    "D.C. United": "D.C. United", "CF Montréal": "CF Montréal",
    "Minnesota United": "Minnesota United FC", "Nashville SC": "Nashville SC",
    "Orlando City": "Orlando City SC", "Portland Timbers": "Portland Timbers",
    "Real Salt Lake": "Real Salt Lake", "St. Louis City": "St. Louis City SC",
    "San Diego FC": "San Diego FC", "FC Cincinnati": "FC Cincinnati",
}
CONTEXT = {
    "MLS": "Major League Soccer", "World Cup 2026": "2026 FIFA World Cup",
    "USMNT": "United States men's national soccer team",
    "Canada men's team": "Canada men's national soccer team",
    "Mexico men's team": "Mexico national football team",
}
CONTROL = {"NFL": "National Football League", "NBA": "National Basketball Association",
           "MLB": "Major League Baseball", "NHL": "National Hockey League"}
EXCLUDE_FROM_TEST = {"San Diego FC"}   # first season was 2025, so its 2025 baseline isn't comparable

GROUP = {**{k: "Host market" for k in HOST}, **{k: "Non-host market" for k in NONHOST},
         **{k: "Context" for k in CONTEXT}, **{k: "Control (other leagues)" for k in CONTROL}}
TITLES = {**HOST, **NONHOST, **CONTEXT, **CONTROL}

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# ------------------------------------------------------------------ download
def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

def resolve(title):
    """Follow Wikipedia redirects so a renamed article is counted under its current title."""
    url = ("https://en.wikipedia.org/w/api.php?action=query&format=json&redirects=1&titles="
           + urllib.parse.quote(title))
    page = next(iter(get_json(url)["query"]["pages"].values()))
    return None if "missing" in page else page["title"]

def pageviews(title):
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
           f"all-access/user/{t}/daily/{START}/{END}")
    items = get_json(url)["items"]
    return pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items})

if os.path.exists("pageviews_daily.csv"):
    daily = pd.read_csv("pageviews_daily.csv", index_col=0, parse_dates=True)
    print("Loaded cached pageviews_daily.csv (delete it to re-download).")
else:
    cols, problems = {}, []
    for label, title in TITLES.items():
        try:
            current = resolve(title)
            if current is None:
                problems.append(f"{label}: article '{title}' not found"); continue
            cols[label] = pageviews(current)
            print(f"  {label:<26} -> {current}")
        except Exception as e:
            problems.append(f"{label}: {e}")
        time.sleep(0.2)
    daily = pd.DataFrame(cols).fillna(0).sort_index()
    daily.to_csv("pageviews_daily.csv")
    for p in problems:
        print("  PROBLEM:", p)

monthly = daily.resample("MS").sum()

# ------------------------------------------------------------------ metrics
def window(col, start, end):
    return daily.loc[start:end, col].sum()

rows = []
for label in daily.columns:
    rows.append(dict(
        label=label, group=GROUP[label],
        pre25=window(label, *PRE["2025"]),  pre26=window(label, *PRE["2026"]),
        post25=window(label, *POST["2025"]), post26=window(label, *POST["2026"]),
    ))
m = pd.DataFrame(rows).set_index("label")
with np.errstate(divide="ignore", invalid="ignore"):
    m["g_pre"]  = np.log(m.pre26 / m.pre25)      # log growth, before the World Cup
    m["g_post"] = np.log(m.post26 / m.post25)    # log growth, after the World Cup

ctrl = m[m.group == "Control (other leagues)"]
ctrl_pre, ctrl_post = ctrl.g_pre.mean(), ctrl.g_post.mean()
m["adj_pre"]  = m.g_pre - ctrl_pre               # growth beyond the general Wikipedia trend
m["adj_post"] = m.g_post - ctrl_post
m["bump"]     = m.adj_post - m.adj_pre           # change in growth after vs before the tournament
pct = lambda x: (np.exp(x) - 1) * 100
m.to_csv("club_metrics.csv")

clubs = m[m.group.isin(["Host market", "Non-host market"])
          & ~m.index.isin(EXCLUDE_FROM_TEST)
          & np.isfinite(m.bump)].copy()

def did(df):
    h = df[df.group == "Host market"].bump
    n = df[df.group == "Non-host market"].bump
    return h.mean() - n.mean(), h, n

def perm_p(df, reps=10_000, seed=7):
    obs, _, _ = did(df)
    rng = np.random.default_rng(seed)
    vals, nh = df.bump.to_numpy(), (df.group == "Host market").sum()
    hits = 0
    for _ in range(reps):
        idx = rng.permutation(len(vals))
        diff = vals[idx[:nh]].mean() - vals[idx[nh:]].mean()
        hits += abs(diff) >= abs(obs)
    return hits / reps

est, h, n = did(clubs)
p = perm_p(clubs)
no_miami = clubs.drop(index="Inter Miami", errors="ignore")
est_nm, _, _ = did(no_miami)
p_nm = perm_p(no_miami)

# Robustness: clubs whose Aug-Nov 2025 baseline was inflated by a star signing
# (Son Heung-min to LAFC and Thomas Mueller to Vancouver, both announced 6 Aug 2025)
STAR_BASELINE = ["LAFC", "Vancouver Whitecaps"]
no_star = clubs.drop(index=STAR_BASELINE, errors="ignore")
est_s, h_s, n_s = did(no_star)
p_s = perm_p(no_star)
no_star3 = no_star.drop(index="Inter Miami", errors="ignore")
est_s3, _, _ = did(no_star3)
p_s3 = perm_p(no_star3)
med_h, med_n = h.median(), n.median()

robust = pd.DataFrame([
    ("All clubs (main test)",                   len(h), len(n), pct(h.mean()), pct(n.mean()), est * 100, p),
    ("Without Inter Miami",                     *[None] * 4, est_nm * 100, p_nm),
    ("Without LAFC and Vancouver",              len(h_s), len(n_s), pct(h_s.mean()), pct(n_s.mean()), est_s * 100, p_s),
    ("Without LAFC, Vancouver and Inter Miami", *[None] * 4, est_s3 * 100, p_s3),
], columns=["Test", "Host clubs", "Non-host clubs", "Host avg bump %", "Non-host avg bump %",
            "Gap (log-points)", "p-value"])
for c in ["Host clubs", "Non-host clubs"]:
    robust[c] = robust[c].map(lambda v: "" if pd.isna(v) else f"{int(v)}")
for c in ["Host avg bump %", "Non-host avg bump %"]:
    robust[c] = robust[c].map(lambda v: "" if pd.isna(v) else f"{v:+.0f}%")
robust["Gap (log-points)"] = robust["Gap (log-points)"].map(lambda v: f"{v:+.1f}")
robust["p-value"] = robust["p-value"].map(lambda v: f"{v:.2f}")

print("\n=== RESULTS ===")
print(f"Control (NFL/NBA/MLB/NHL) YoY growth: before {pct(ctrl_pre):+.1f}%, after {pct(ctrl_post):+.1f}%")
for k in CONTEXT:
    if k in m.index:
        print(f"{k:<20} adjusted YoY: before {pct(m.loc[k,'adj_pre']):+6.1f}%   after {pct(m.loc[k,'adj_post']):+6.1f}%")
print(f"\nHost-market clubs:     mean bump {pct(h.mean()):+.1f}%  (n={len(h)})")
print(f"Non-host-market clubs: mean bump {pct(n.mean()):+.1f}%  (n={len(n)})")
print(f"Difference-in-differences: {est*100:+.1f} log-points, permutation p = {p:.3f}")
print(f"Without Inter Miami:       {est_nm*100:+.1f} log-points, permutation p = {p_nm:.3f}")
print(f"Without LAFC & Vancouver:  {est_s*100:+.1f} log-points, permutation p = {p_s:.3f}")
print(f"Median bump: host {pct(med_h):+.1f}%, non-host {pct(med_n):+.1f}%")

# ------------------------------------------------------------------ charts
def style(fig, height=380, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=20, t=10, b=40),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=TEXT),
                      hoverlabel=dict(bgcolor="white", font_size=13), showlegend=legend,
                      legend=dict(orientation="h", y=-0.15, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT2)
    return fig

def wc_band(fig):
    fig.add_vrect(x0=WC_START, x1=WC_END, fillcolor="#efefef", line_width=0, layer="below")
    fig.add_annotation(x=WC_START, y=1, yref="paper", text="World Cup", showarrow=False,
                       xanchor="left", xshift=4, font=dict(color=TEXT2, size=12))

to_div = lambda fig: fig.to_html(full_html=False, include_plotlyjs=False,
                                 config={"displayModeBar": False, "responsive": True})

# Index each series to its own 2025 monthly average = 100
base = monthly.loc["2025"].mean()
idx = monthly.div(base) * 100
idx = idx.loc["2024-01-01":]

# 1. League & national-team interest vs other leagues
f1 = go.Figure()
lines = [("MLS", BLUE), ("USMNT", ORANGE), ("Canada men's team", AQUA)]
for name, color in lines:
    if name in idx:
        f1.add_scatter(x=idx.index, y=idx[name], name=name, mode="lines", line=dict(color=color, width=2),
                       hovertemplate=f"<b>{name}</b><br>%{{x|%b %Y}}: %{{y:.0f}}<extra></extra>")
ctrl_cols = [c for c in CONTROL if c in idx]
f1.add_scatter(x=idx.index, y=idx[ctrl_cols].mean(axis=1), name="Other leagues (avg)", mode="lines",
               line=dict(color=TEXT2, width=2, dash="dot"),
               hovertemplate="<b>Other leagues</b><br>%{x|%b %Y}: %{y:.0f}<extra></extra>")
wc_band(f1); style(f1)
f1.update_yaxes(title_text="Pageviews index (2025 avg = 100)", title_font_color=TEXT2)

# 2. Host vs non-host clubs (median of each club's index)
in_test = clubs.index
f2 = go.Figure()
for grp, color in [("Host market", BLUE), ("Non-host market", ORANGE)]:
    members = [c for c in in_test if m.loc[c, "group"] == grp]
    f2.add_scatter(x=idx.index, y=idx[members].median(axis=1), name=f"{grp} clubs", mode="lines",
                   line=dict(color=color, width=2),
                   hovertemplate=f"<b>{grp}</b><br>%{{x|%b %Y}}: %{{y:.0f}}<extra></extra>")
wc_band(f2); style(f2)
f2.update_yaxes(title_text="Median club index (2025 avg = 100)", title_font_color=TEXT2)

# 3. Per-club World Cup bump
cs = clubs.sort_values("bump")
f3 = go.Figure()
for grp, color in [("Host market", BLUE), ("Non-host market", ORANGE)]:
    s = cs[cs.group == grp]
    f3.add_scatter(x=pct(s.bump), y=s.index, mode="markers", name=grp,
                   marker=dict(color=color, size=11, line=dict(color="white", width=2)),
                   customdata=np.c_[pct(s.adj_pre), pct(s.adj_post)],
                   hovertemplate="<b>%{y}</b><br>Bump: %{x:+.0f}%<br>Before: %{customdata[0]:+.0f}% YoY"
                                 "<br>After: %{customdata[1]:+.0f}% YoY<extra></extra>")
f3.add_vline(x=0, line=dict(color=TEXT2, width=1))
style(f3, 640)
f3.update_yaxes(categoryorder="array", categoryarray=list(cs.index))
f3.update_xaxes(title_text="Change in YoY growth, after vs before the World Cup (trend-adjusted)",
                ticksuffix="%", title_font_color=TEXT2)

# ------------------------------------------------------------------ page
def tile(v, l):
    return f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>'

mls_post = pct(m.loc["MLS", "adj_post"]) if "MLS" in m.index else float("nan")
share_up_h = (h > 0).mean() * 100
share_up_n = (n > 0).mean() * 100
med_all = pct(clubs.bump.median())
if p_s < 0.05 and est_s > 0:
    verdict = (f"Host-market clubs gained more. Even after removing two clubs distorted by 2025 star signings "
               f"(LAFC, Vancouver), host clubs rose {pct(h_s.mean()):+.0f}% vs {pct(n_s.mean()):+.0f}% for non-host clubs "
               f"(p = {p_s:.2f}).")
else:
    verdict = (f"No host-city effect. After removing two clubs distorted by 2025 star signings (LAFC, Vancouver), "
               f"host and non-host clubs gained about the same ({pct(h_s.mean()):+.0f}% vs {pct(n_s.mean()):+.0f}%, "
               f"p = {p_s:.2f}). Interest rose across the league instead: the typical club was up {med_all:+.0f}% "
               f"after the tournament compared with before it.")

table = (clubs.assign(Group=clubs.group,
                      Before=lambda d: pct(d.adj_pre).round(0).astype(int).astype(str) + "%",
                      After=lambda d: pct(d.adj_post).round(0).astype(int).astype(str) + "%",
                      Bump=lambda d: pct(d.bump).round(0).astype(int).astype(str) + "%")
              .sort_values("bump", ascending=False)[["Group", "Before", "After", "Bump"]])
table.index.name = "Club"
table = table.reset_index()

page = f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>World Cup 2026 Fan Interest | {html.escape(AUTHOR)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:{TEXT};background:#fafafa}}
 main{{max-width:1100px;margin:0 auto;padding:32px 20px 60px}}
 h1{{font-size:30px;margin:0 0 6px}} h2{{font-size:20px;margin:0 0 4px}}
 .sub,.note{{color:{TEXT2}}} .sub{{font-size:16px;line-height:1.5;margin:0 0 24px}} .note{{font-size:13px;line-height:1.5;margin:8px 0 0}}
 .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:20px}}
 .tile,.card{{background:#fff;border:1px solid {GRID};border-radius:10px}}
 .tile{{padding:16px 18px}} .tile .v{{font-size:30px;font-weight:650}} .tile .l{{color:{TEXT2};font-size:14px;margin-top:4px;line-height:1.35}}
 .card{{padding:20px;margin-bottom:20px}} .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
 @media(max-width:800px){{.grid2{{grid-template-columns:1fr}}}}
 table{{border-collapse:collapse;width:100%;font-size:14px;margin-top:10px}}
 th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid {GRID}}} th{{color:{TEXT2}}} td{{font-variant-numeric:tabular-nums}}
 .verdict{{font-size:17px;line-height:1.5;margin:0}} footer{{color:{TEXT2};font-size:13px}} a{{color:{BLUE}}}
</style></head><body><main>
<h1>Did the 2026 World Cup create lasting soccer fans?</h1>
<p class="sub">Fan interest in all 30 MLS clubs, the league and the host national teams, measured with daily Wikipedia
pageviews from Jan 2023 to Nov 2026. Clubs in World Cup host markets are compared with clubs in non-host markets,
after adjusting for the overall trend on NFL, NBA, MLB and NHL pages.</p>

<div class="tiles">
 {tile(f"{med_all:+.0f}%", "typical (median) club's rise in interest after the tournament vs before")}
 {tile(f"{pct(h_s.mean()):+.0f}%", "average bump, host-market clubs (excluding LAFC &amp; Vancouver)")}
 {tile(f"{pct(n_s.mean()):+.0f}%", "average bump, non-host-market clubs")}
 {tile(f"p = {p_s:.2f}", "permutation test: host vs non-host difference (robust version)")}
 {tile(f"{mls_post:+.0f}%", "the league's own MLS page, Aug-Nov 2026 vs 2025, beyond the other-leagues trend")}
</div>

<div class="card"><p class="verdict"><b>Answer:</b> {html.escape(verdict)}
 {share_up_h:.0f}% of host-market clubs and {share_up_n:.0f}% of non-host clubs grew faster after the tournament than before it.
 The median club bump was {pct(med_h):+.0f}% in host markets and {pct(med_n):+.0f}% in non-host markets.</p></div>

<div class="card"><h2>Robustness checks</h2>
<p class="note">LAFC and Vancouver announced Son Heung-min and Thomas Müller on 6 Aug 2025, which inflated their Aug-Nov 2025
baseline. Inter Miami carries the Messi effect. Removing them tests whether a few star-driven clubs explain the result.
A negative gap means host-market clubs gained less than non-host clubs.</p>
{robust.to_html(index=False, border=0)}</div>

<div class="card"><h2>League and national-team interest</h2>
<p class="note">Monthly pageviews, each series indexed to its own 2025 average. The dotted line is the average of the other four leagues.</p>
{to_div(f1)}</div>

<div class="grid2">
 <div class="card"><h2>Host vs non-host market clubs</h2>
 <p class="note">Median club index. San Diego FC is excluded (its first season was 2025).</p>{to_div(f2)}</div>
 <div class="card"><h2>The World Cup bump, club by club</h2>
 <p class="note">Growth after the tournament minus growth before it, both year-over-year and trend-adjusted.</p>{to_div(f3)}</div>
</div>

<div class="card"><h2>Club detail</h2>
<p class="note">Before = Feb-May 2026 vs 2025. After = Aug-Nov 2026 vs 2025. Both adjusted for the other-leagues trend.</p>
{table.to_html(index=False, border=0)}</div>

<div class="card"><h2>Method &amp; limitations</h2><p class="note">
<b>Data:</b> Wikimedia Pageviews API, English Wikipedia, all devices, human traffic only; redirects resolved to current titles.
<b>Design:</b> difference-in-differences on log growth; trend adjustment uses NFL/NBA/MLB/NHL pages; significance from a
10,000-shuffle permutation test of host labels. <b>Limitations:</b> pageviews measure curiosity, not ticket sales or loyalty;
English Wikipedia under-represents Spanish- and French-speaking fans; playoff runs and star signings move individual clubs;
overall Wikipedia traffic is shifting as search engines show AI answers, which the control adjustment only partly removes.
<b>What the design can and cannot show:</b> comparing host with non-host markets isolates the local effect of hosting.
The league-wide rise cannot be attributed to the World Cup alone, because other things changed in 2026 for every club,
including how MLS matches are broadcast.
</p></div>
<footer>Built by {html.escape(AUTHOR)} · <a href="https://www.mirnaneves.com">mirnaneves.com</a> ·
Data: Wikimedia Foundation (CC0). Independent analysis.</footer>
</main></body></html>"""

os.makedirs("dashboard", exist_ok=True)
with open("dashboard/index.html", "w", encoding="utf-8") as f:
    f.write(page)
print("\nSaved dashboard/index.html")
