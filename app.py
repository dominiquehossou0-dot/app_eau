import json, time, math, os, sys
from datetime import datetime, timedelta
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import requests
import numpy as np

app = Flask(__name__, static_folder='.')
CORS(app)

# ══════════════════════════════════════════════════════════════════
#  STATIONS DU BASSIN DE L'OUÉMÉ
# ══════════════════════════════════════════════════════════════════

STATIONS = {
    'beterou': {
        'name':    'Bétérou',
        'lat':     9.20,
        'lon':     2.27,
        'alt_m':   350,
        'desc':    'Station hydrométrique nord — Ouémé supérieur',
        'area_km2': 10605,
    },
    'save': {
        'name':    'Savè',
        'lat':     8.03,
        'lon':     2.48,
        'alt_m':   195,
        'desc':    'Station hydrométrique centrale — Ouémé moyen',
        'area_km2': 23600,
    },
    'bonou': {
        'name':    'Bonou (Exutoire)',
        'lat':     6.90,
        'lon':     2.45,
        'alt_m':   20,
        'desc':    'Exutoire — Ouémé inférieur · Golfe du Bénin',
        'area_km2': 50000,
    },
    'parakou': {
        'name':    'Parakou',
        'lat':     9.34,
        'lon':     2.63,
        'alt_m':   392,
        'desc':    'Station météo nord-est — bassin supérieur',
        'area_km2': 8000,
    },
}

# ══════════════════════════════════════════════════════════════════
#  MODÈLE GR2M
# ══════════════════════════════════════════════════════════════════

class GR2M:
    """
    Modèle pluie-débit mensuel GR2M (Mouelhi et al., 2006)
    Paramètres calés sur l'Ouémé à Bétérou
    """
    X1 = 300    # Capacité réservoir sol (mm)
    X2 = 1.25   # Coefficient routage nappe

    @classmethod
    def run(cls, P_arr, ETP_arr, S0=0.5, A_km2=50000):
        S = cls.X1 * S0
        results = []
        for _ in range(3):  # warm-up
            results = []
            for P, ETP in zip(P_arr, ETP_arr):
                Pn = max(0.0, P - ETP * 0.5)
                En = max(0.0, ETP * 0.5 - P)
                if Pn > 0:
                    Ps = cls.X1*(1-(S/cls.X1)**2)*math.tanh(Pn/cls.X1)/(1+(S/cls.X1)*math.tanh(Pn/cls.X1))
                else:
                    Ps = 0.0
                if En > 0:
                    Es = S*(2-S/cls.X1)*math.tanh(En/cls.X1)/(1+(1-S/cls.X1)*math.tanh(En/cls.X1))
                else:
                    Es = 0.0
                S = max(1.0, min(cls.X1, S + Ps - Es))
                ETR = min(P + S*0.05, ETP*0.9)
                Perc = S*(1-1/math.sqrt(1+(S/(9*cls.X1))**2))
                S = max(1.0, S-Perc)
                R   = max(0.0, P - ETP*0.5 - Ps)*0.6
                Qmm = R + Perc*cls.X2
                Q   = Qmm * A_km2 * 1e3 / (30*86400)
                results.append({
                    'P':     round(P,1),
                    'ETP':   round(ETP,1),
                    'ETR':   round(ETR,1),
                    'R':     round(R,1),
                    'Perc':  round(Perc,1),
                    'S_pct': round(S/cls.X1*100,1),
                    'Q':     round(Q,1),
                    'Qmm':   round(Qmm,1),
                    'crue':  round(min(10, Q/50),2),
                })
        return results

# ══════════════════════════════════════════════════════════════════
#  COLLECTEURS DE DONNÉES RÉELLES
# ══════════════════════════════════════════════════════════════════

_cache = {}   # cache mémoire simple

def cache_key(fn, *args):
    return f"{fn}:{'|'.join(str(a) for a in args)}"

def fetch_openmeteo_historical(lat, lon, days_back=365):
    """
    Open-Meteo Historical API — ERA5 reanalysis
    Données journalières : précipitations, température, ETP
    Résolution spatiale : ~9 km (ERA5)
    Source : Copernicus Climate Change Service (C3S)
    """
    key = cache_key('openmeteo_hist', lat, lon, days_back)
    if key in _cache:
        return _cache[key]

    end   = datetime.utcnow().date()
    start = end - timedelta(days=days_back)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        'latitude':  lat,
        'longitude': lon,
        'start_date': str(start),
        'end_date':   str(end),
        'daily': ','.join([
            'precipitation_sum',
            'temperature_2m_max',
            'temperature_2m_min',
            'et0_fao_evapotranspiration',
            'windspeed_10m_max',
            'shortwave_radiation_sum',
        ]),
        'timezone': 'Africa/Porto-Novo',
    }
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        raw = r.json()
        result = {
            'source':   'Open-Meteo ERA5 Reanalysis (Copernicus/ECMWF)',
            'lat':       lat, 'lon': lon,
            'dates':     raw['daily']['time'],
            'P_daily':   [v if v is not None else 0.0 for v in raw['daily']['precipitation_sum']],
            'Tmax':      raw['daily']['temperature_2m_max'],
            'Tmin':      raw['daily']['temperature_2m_min'],
            'ETP_daily': [v if v is not None else 4.0 for v in raw['daily']['et0_fao_evapotranspiration']],
            'wind':      raw['daily']['windspeed_10m_max'],
            'radiation': raw['daily']['shortwave_radiation_sum'],
        }
        _cache[key] = result
        return result
    except Exception as e:
        print(f"[WARN] Open-Meteo historical failed: {e}")
        return None


def fetch_openmeteo_forecast(lat, lon):
    """
    Open-Meteo Forecast — GFS + ICON + ECMWF
    Prévisions 16 jours
    """
    key = cache_key('openmeteo_fc', lat, lon)
    if key in _cache and (time.time() - _cache.get(key+'_ts', 0)) < 3600:
        return _cache[key]

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        'latitude':  lat,
        'longitude': lon,
        'daily': ','.join([
            'precipitation_sum',
            'temperature_2m_max',
            'temperature_2m_min',
            'et0_fao_evapotranspiration',
            'precipitation_probability_max',
            'weathercode',
        ]),
        'timezone':     'Africa/Porto-Novo',
        'forecast_days': 16,
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        raw = r.json()
        result = {
            'source':        'Open-Meteo GFS/ICON/ECMWF Forecast',
            'dates':         raw['daily']['time'],
            'P_daily':       [v if v is not None else 0.0 for v in raw['daily']['precipitation_sum']],
            'Tmax':          raw['daily']['temperature_2m_max'],
            'Tmin':          raw['daily']['temperature_2m_min'],
            'ETP_daily':     [v if v is not None else 4.0 for v in raw['daily']['et0_fao_evapotranspiration']],
            'precip_prob':   raw['daily']['precipitation_probability_max'],
            'weathercode':   raw['daily']['weathercode'],
        }
        _cache[key] = result
        _cache[key+'_ts'] = time.time()
        return result
    except Exception as e:
        print(f"[WARN] Open-Meteo forecast failed: {e}")
        return None


def fetch_nasa_power(lat, lon, years_back=2):
    """
    NASA POWER API — Données satellite MERRA-2
    Rayonnement solaire, température, humidité
    Résolution : 0.5° × 0.625° (~55 km)
    Source : NASA Langley Research Center
    """
    key = cache_key('nasa_power', lat, lon, years_back)
    if key in _cache:
        return _cache[key]

    end   = datetime.utcnow()
    start = end - timedelta(days=365*years_back)

    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        'parameters': 'PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,ALLSKY_SFC_SW_DWN,RH2M,WS2M',
        'community':  'AG',
        'longitude':  lon,
        'latitude':   lat,
        'start':      start.strftime('%Y%m'),
        'end':        end.strftime('%Y%m'),
        'format':     'JSON',
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        raw = r.json()
        props = raw['properties']['parameter']
        # Extraire séries temporelles
        dates  = list(props['PRECTOTCORR'].keys())
        P_mm   = [props['PRECTOTCORR'][d]*30 for d in dates]   # mm/jour → mm/mois
        T2M    = [props['T2M'][d]             for d in dates]
        T2Mmax = [props['T2M_MAX'][d]         for d in dates]
        T2Mmin = [props['T2M_MIN'][d]         for d in dates]
        RAD    = [props['ALLSKY_SFC_SW_DWN'][d] for d in dates]
        RH     = [props['RH2M'][d]            for d in dates]
        result = {
            'source':  'NASA POWER MERRA-2 Satellite (Langley RC)',
            'dates':    dates,
            'P_mm':     P_mm,
            'T2M':      T2M,
            'T2M_max':  T2Mmax,
            'T2M_min':  T2Mmin,
            'radiation':RAD,
            'RH':       RH,
        }
        _cache[key] = result
        return result
    except Exception as e:
        print(f"[WARN] NASA POWER failed: {e}")
        return None


def daily_to_monthly(dates, values):
    """Agrège des données journalières en sommes/moyennes mensuelles."""
    monthly = {}
    for d, v in zip(dates, values):
        if v is None: v = 0
        ym = d[:7]  # 'YYYY-MM'
        if ym not in monthly:
            monthly[ym] = []
        monthly[ym].append(float(v))
    return {k: sum(v) for k, v in monthly.items()}, {k: sum(v)/len(v) for k, v in monthly.items()}


def hargreaves_etp(Tmax, Tmin, Tmean, Ra):
    """Hargreaves-Samani ETP (mm/jour) depuis données NASA POWER."""
    if None in (Tmax, Tmin, Tmean, Ra):
        return 4.0
    TD = max(0.1, Tmax - Tmin)
    return 0.0023 * (Tmean + 17.8) * math.sqrt(TD) * Ra * 0.408


# ══════════════════════════════════════════════════════════════════
#  ASSEMBLAGE DES DONNÉES
# ══════════════════════════════════════════════════════════════════

def build_dataset(station_id='beterou', scenario='normal', days=365*2, s0=0.5):
    """
    Assemble les données réelles + applique le modèle GR2M.
    Retourne un dict JSON-serializable complet.
    """
    sta = STATIONS[station_id]
    lat, lon = sta['lat'], sta['lon']
    A   = sta['area_km2']

    now_iso = datetime.utcnow().isoformat() + 'Z'

    # ── Récupération données ──
    hist = fetch_openmeteo_historical(lat, lon, days_back=min(days, 730))
    fc   = fetch_openmeteo_forecast(lat, lon)
    nasa = fetch_nasa_power(lat, lon, years_back=2)

    # ── Données de fallback si APIs hors ligne ──
    P_REF  = [20,35,80,110,145,175,145,175,195,155,50,15]
    ETP_REF= [135,130,125,120,115,110,108,105,108,112,125,132]

    # ── Construction séries mensuelles ──
    months_data = []

    if hist:
        P_monthly_sum, _ = daily_to_monthly(hist['dates'], hist['P_daily'])
        ETP_monthly_sum, ETP_monthly_avg = daily_to_monthly(hist['dates'], hist['ETP_daily'])
        Tmax_m, Tmax_avg = daily_to_monthly(hist['dates'], hist['Tmax'])
        Tmin_m, Tmin_avg = daily_to_monthly(hist['dates'], hist['Tmin'])
        rad_m, rad_avg   = daily_to_monthly(hist['dates'], hist['radiation'])

        sorted_months = sorted(P_monthly_sum.keys())
        for ym in sorted_months:
            mo_idx = int(ym[5:7]) - 1
            P_raw = P_monthly_sum.get(ym, P_REF[mo_idx])
            ETP_raw = ETP_monthly_sum.get(ym, ETP_REF[mo_idx])
            # Appliquer scénario
            if scenario == 'drought':
                P_mod = P_raw * 0.38
            elif scenario == 'flood':
                P_mod = P_raw * 2.10
            else:
                P_mod = P_raw
            months_data.append({
                'ym':  ym,
                'P':   round(P_mod, 1),
                'P_raw': round(P_raw, 1),
                'ETP': round(max(50, ETP_raw), 1),
                'Tmax':round(Tmax_avg.get(ym, 32), 1),
                'Tmin':round(Tmin_avg.get(ym, 20), 1),
                'rad': round(rad_avg.get(ym, 18), 1),
            })
    else:
        # Fallback : données climatologiques de référence
        base = datetime.utcnow()
        for i in range(min(days//30, 24)):
            d = base - timedelta(days=30*(24-i))
            mo_idx = d.month - 1
            P_raw = P_REF[mo_idx]
            if scenario == 'drought': P_mod = P_raw*0.38
            elif scenario == 'flood': P_mod = P_raw*2.10
            else: P_mod = P_raw
            months_data.append({
                'ym':  d.strftime('%Y-%m'),
                'P':   round(P_mod,1),
                'P_raw': round(P_raw,1),
                'ETP': round(ETP_REF[mo_idx],1),
                'Tmax':32, 'Tmin':20, 'rad':18,
            })

    if not months_data:
        return {'error': 'Aucune donnée disponible'}

    # ── GR2M ──
    P_arr   = [m['P']   for m in months_data]
    ETP_arr = [m['ETP'] for m in months_data]
    hydro   = GR2M.run(P_arr, ETP_arr, S0=s0, A_km2=A)

    # Fusionner résultats hydro dans months_data
    for i, m in enumerate(months_data):
        m.update(hydro[i])

    # ── Prévisions ──
    forecasts = []
    if fc:
        for j, d in enumerate(fc['dates'][:16]):
            forecasts.append({
                'date':        d,
                'P_mm':        fc['P_daily'][j],
                'Tmax':        fc['Tmax'][j],
                'Tmin':        fc['Tmin'][j],
                'ETP_mm':      fc['ETP_daily'][j],
                'precip_prob': fc.get('precip_prob', [None]*16)[j],
                'wcode':       fc.get('weathercode', [0]*16)[j],
            })

    # ── Données NASA satellitaires ──
    nasa_data = None
    if nasa:
        nasa_data = {
            'source':    nasa['source'],
            'dates':     nasa['dates'][-12:],
            'P_mm':      nasa['P_mm'][-12:],
            'radiation': nasa['radiation'][-12:],
            'T2M':       nasa['T2M'][-12:],
            'RH':        nasa['RH'][-12:],
        }

    # ── Données journalières récentes (30 derniers jours) ──
    daily_recent = []
    if hist:
        for i in range(-30, 0):
            try:
                daily_recent.append({
                    'date': hist['dates'][i],
                    'P_mm': hist['P_daily'][i],
                    'ETP_mm': hist['ETP_daily'][i],
                    'Tmax':  hist['Tmax'][i],
                    'Tmin':  hist['Tmin'][i],
                })
            except:
                pass

    # ── KPIs globaux ──
    Qs   = [m['Q']   for m in months_data]
    ETRs = [m['ETR'] for m in months_data]
    Rs   = [m['R']   for m in months_data]
    Rcs  = [m['Perc']for m in months_data]
    Ps   = [m['P']   for m in months_data]

    n = len(Qs)
    kpis = {
        'Q_mean':     round(sum(Qs)/n, 1),
        'Q_max':      round(max(Qs), 1),
        'Q_min':      round(min(Qs), 2),
        'ETR_annual': round(sum(ETRs)/n*12, 0),
        'R_mean':     round(sum(Rs)/n, 1),
        'Rech_mean':  round(sum(Rcs)/n, 1),
        'P_annual':   round(sum(Ps)/n*12, 0),
        'deficit':    round(sum(max(0, e-p) for e,p in zip(ETP_arr, P_arr)), 0),
        'crue_idx':   round(min(10, max(Qs)/50), 1),
        'Q_cv':       round(
            (sum((q - sum(Qs)/n)**2 for q in Qs)/n)**0.5 / (sum(Qs)/n)
            if sum(Qs)/n > 0 else 0, 2),
    }

    return {
        'meta': {
            'generated_at':  now_iso,
            'station':       sta,
            'scenario':      scenario,
            'n_months':      len(months_data),
            'data_sources': [
                hist['source'] if hist else 'FALLBACK climatologique',
                nasa['source'] if nasa else None,
                fc['source']   if fc   else None,
            ],
            'model':         'GR2M · Mouelhi et al. (2006)',
            'version':       'HYDRO·TWIN v3.0 · INE/UAC',
        },
        'monthly':    months_data,
        'forecasts':  forecasts,
        'nasa':       nasa_data,
        'daily':      daily_recent,
        'kpis':       kpis,
    }


# ══════════════════════════════════════════════════════════════════
#  ROUTES FLASK
# ══════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Sert le fichier HTML principal."""
    return send_from_directory('.', 'hydrotwin_app.html')


@app.route('/api/data')
def api_data():
    """
    GET /api/data
    Params : station, scenario, days, s0
    Returns : JSON complet avec données réelles + GR2M
    """
    station  = request.args.get('station',  'beterou')
    scenario = request.args.get('scenario', 'normal')
    days     = int(request.args.get('days',     '730'))
    s0       = float(request.args.get('s0',     '0.5'))

    if station not in STATIONS:
        return jsonify({'error': f'Station inconnue: {station}'}), 400
    if scenario not in ('normal', 'drought', 'flood', 'compare'):
        return jsonify({'error': f'Scénario invalide: {scenario}'}), 400

    print(f"[API] /data station={station} scenario={scenario} days={days}")
    dataset = build_dataset(station, scenario, days, s0)
    return jsonify(dataset)


@app.route('/api/stations')
def api_stations():
    return jsonify(STATIONS)


@app.route('/api/forecast')
def api_forecast():
    station = request.args.get('station', 'beterou')
    sta = STATIONS.get(station)
    if not sta:
        return jsonify({'error': 'Station inconnue'}), 400
    fc = fetch_openmeteo_forecast(sta['lat'], sta['lon'])
    return jsonify(fc or {'error': 'Prévisions indisponibles'})


@app.route('/api/compare')
def api_compare():
    """Compare les 3 scénarios sur la station choisie."""
    station = request.args.get('station', 'beterou')
    days    = int(request.args.get('days', '365'))
    result  = {}
    for scen in ('normal', 'drought', 'flood'):
        d = build_dataset(station, scen, days)
        result[scen] = {
            'kpis':  d['kpis'],
            'Q':     [m['Q']    for m in d['monthly']],
            'P':     [m['P']    for m in d['monthly']],
            'ETR':   [m['ETR']  for m in d['monthly']],
            'R':     [m['R']    for m in d['monthly']],
            'dates': [m['ym']   for m in d['monthly']],
        }
    return jsonify(result)


@app.route('/api/export/json')
def export_json():
    station  = request.args.get('station',  'beterou')
    scenario = request.args.get('scenario', 'normal')
    dataset  = build_dataset(station, scenario)
    return jsonify(dataset)


@app.route('/api/export/csv')
def export_csv():
    from flask import Response
    station  = request.args.get('station',  'beterou')
    scenario = request.args.get('scenario', 'normal')
    dataset  = build_dataset(station, scenario)
    lines    = ['Date,P_mm,ETP_mm,ETR_mm,R_mm,Recharge_mm,S_pct,Q_m3s,Crue_idx']
    for m in dataset['monthly']:
        lines.append(','.join(str(m.get(k,'')) for k in
            ['ym','P','ETP','ETR','R','Perc','S_pct','Q','crue']))
    csv_data = '\n'.join(lines)
    return Response(csv_data, mimetype='text/csv',
                    headers={'Content-Disposition': f'attachment;filename=hydrotwin_{station}_{scenario}.csv'})


@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'version': 'HYDRO·TWIN v3.0',
        'time': datetime.utcnow().isoformat(),
        'cached_keys': len(_cache),
    })


# ══════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════════╗
║  HYDRO·TWIN v3.0 — Serveur démarré                      ║
║                                                          ║
║  → http://localhost:5000                                 ║
║  → http://localhost:5000/api/data?station=beterou        ║
║  → http://localhost:5000/api/compare                     ║
║  → http://localhost:5000/api/export/csv                  ║
║                                                          ║
║  Sources : Open-Meteo ERA5 · NASA POWER MERRA-2          ║
║  INE/UAC · Licence GIRE                                  ║
╚══════════════════════════════════════════════════════════╝
""")
    app.run(debug=True, port=5000, host='0.0.0.0')