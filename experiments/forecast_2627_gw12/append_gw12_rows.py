#!/usr/bin/env python3
"""Append the 10 GW12-window rows (27-29 Nov 2026) to a football-data.co.uk
E0_2627.csv snapshot whose feed ended 23 Nov 2026, producing the exact input
used for the post-GW12 forecast (hash-pinned in INPUT_HASHES.txt).

Usage: python3 scripts/fetch_data.py   # then:
       python3 experiments/forecast_2627_gw12/append_gw12_rows.py
Stats verified against the sources listed in PROVENANCE.md (independent of the
football-data feed). HT fields blank where unverified - unused by both models.
"""
import csv, shutil, os
shutil.rmtree('data_live', ignore_errors=True)
shutil.copytree('data', 'data_live')
path='data_live/E0_2627.csv'
rows=list(csv.reader(open(path,encoding='utf-8-sig')))
hdr=rows[0]
def mk(date,home,away,fthg,ftag,ftr,hthg,htag,htr,hxg,axg,hs,as_,hst,ast,hc,ac):
    d={c:'' for c in hdr}
    d.update({'Div':'E0','Date':date,'Time':'','HomeTeam':home,'AwayTeam':away,'FTHG':fthg,'FTAG':ftag,'FTR':ftr,
              'HTHG':hthg,'HTAG':htag,'HTR':htr,'HxG':hxg,'AxG':axg,'HS':hs,'AS':as_,'HST':hst,'AST':ast,'HC':hc,'AC':ac})
    return [d[c] for c in hdr]
new=[
 mk('27/11/2026',"Nott'm Forest",'Chelsea','3','2','H','1','0','H','1.45','1.22','10','9','7','3','1','2'),
 mk('28/11/2026','Man United','Brentford','0','4','A','0','2','A','2.39','2.30','25','12','8','4','5','5'),
 mk('28/11/2026','Leeds','Coventry','3','0','H','','','','2.93','0.57','22','8','6','3','9','3'),
 mk('28/11/2026','Ipswich','Aston Villa','2','2','D','1','2','A','0.93','2.24','14','21','5','8','4','7'),
 mk('29/11/2026','Everton','Liverpool','1','1','D','1','1','D','0.71','1.49','14','21','4','3','5','9'),
 mk('29/11/2026','Brighton','Newcastle','0','1','A','','','','','','25','6','8','2','3','5'),
 mk('29/11/2026','Crystal Palace','Hull','2','3','A','','','','','','9','11','4','5','5','5'),
 mk('29/11/2026','Fulham','Bournemouth','1','2','A','','','','','','8','11','3','6','3','2'),
 mk('29/11/2026','Sunderland','Tottenham','0','2','A','','','','','','7','10','1','4','1','5'),
 mk('29/11/2026','Arsenal','Man City','2','2','D','','','','','','13','15','5','5','6','3'),
]
with open(path,'a',newline='') as f:
    w=csv.writer(f)
    for r in new: w.writerow(r)
rr=[r for r in csv.DictReader(open(path,encoding='utf-8-sig')) if r.get('FTHG','').strip()]
print("played now:",len(rr))
