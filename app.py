"""MAZA Intelligence - Flask dashboard for didactic simulated sales and stock.
The ML pipeline is a CLASSIFIER of existing transaction reorder alerts; stock uploads
are inspected using a deterministic reorder-point rule, not by the ML classifier.
"""
from __future__ import annotations

import io
import os
import re
import secrets
import unicodedata
import warnings
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_file, session, url_for)
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
INSTANCE = ROOT / 'instance'
UPLOADS = INSTANCE / 'uploads'
UPLOADS.mkdir(parents=True, exist_ok=True)
MODEL_FILE = DATA / 'modelo_clasificacion_maza_bank.joblib'
BASE_FILE = DATA / 'MAZA_base_corregida_v2.csv'
PREDICT_THRESHOLD = .50
MAX_ROWS = 30000
MAX_SIZE = 12 * 1024 * 1024

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get('MAZA_SECRET_KEY') or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=MAX_SIZE,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
)

# Hard-coded according to the original Bank-format notebook's explicit exclusions.
EXCLUDE_COLS = {'id_venta', 'fecha', 'necesita_reposicion', 'stock_antes',
                'stock_despues', 'punto_reorden', 'pedido_reposicion_generado',
                'entradas_desde_ultima_venta', 'importe_venta_bs'}


def csrf() -> str:
    if 'csrf' not in session:
        session['csrf'] = secrets.token_urlsafe(24)
    return session['csrf']


@app.context_processor
def inject_globals():
    return {'csrf_token': csrf(), 'current_year': datetime.now().year}


def verify_post():
    if not session.get('csrf') or not secrets.compare_digest(session['csrf'].encode('utf-8'), request.form.get('_csrf', '').encode('utf-8')):
        abort(400, 'Solicitud caducada. Actualiza la página e intenta de nuevo.')


@app.before_request
def require_login():
    if request.endpoint in ('login', 'static'):
        return None
    if not session.get('maza_authenticated'):
        return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('maza_authenticated'):
        return redirect(url_for('analitica'))
    error = None
    if request.method == 'POST':
        verify_post()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        expected = os.environ.get('MAZA_PASSWORD')
        if not expected:
            error = 'Configura MAZA_PASSWORD en la terminal antes de iniciar el servidor.'
        elif (secrets.compare_digest(username.encode('utf-8'), b'MAZA')
              and secrets.compare_digest(password.encode('utf-8'), expected.encode('utf-8'))):
            session.clear()
            session['maza_authenticated'] = True
            return redirect(url_for('analitica'))
        else:
            error = 'Usuario o contraseña incorrectos.'
    return render_template('login.html', error=error)


@app.post('/logout')
def logout():
    verify_post()
    session.clear()
    return redirect(url_for('login'))


@app.after_request
def private_pages(response):
    if request.endpoint != 'static':
        response.headers['Cache-Control'] = 'no-store'
    return response


@lru_cache(maxsize=1)
def load_sales():
    df = pd.read_csv(BASE_FILE, encoding='utf-8-sig', low_memory=False)
    if df.empty or 'necesita_reposicion' not in df:
        raise RuntimeError('La base MAZA está incompleta.')
    df['periodo'] = pd.to_datetime(df['fecha'], errors='coerce').dt.to_period('M').astype(str)
    return df


def normalize_key(s: str) -> str:
    s = unicodedata.normalize('NFD', str(s).strip().lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z0-9]+', '_', s).strip('_')


@lru_cache(maxsize=1)
def load_model():
    # A scikit-learn 1.6.1 .joblib should preferably be loaded under 1.6.1.
    # Workaround for known sklearn 1.8 private class change, no refitting.
    import sklearn.compose._column_transformer as ct
    if not hasattr(ct, '_RemainderColsList'):
        class _RemainderColsList(list):
            pass
        ct._RemainderColsList = _RemainderColsList
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        model = joblib.load(MODEL_FILE)
    for _, transformer, _ in model.named_steps['preprocesador'].transformers_:
        if hasattr(transformer, 'named_steps'):
            for step in transformer.named_steps.values():
                if step.__class__.__name__ == 'SimpleImputer' and not hasattr(step, '_fill_dtype'):
                    step._fill_dtype = step._fit_dtype
    return model


def predict_df(df: pd.DataFrame):
    model = load_model()
    required = list(model.feature_names_in_)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError('Faltan columnas para el modelo: ' + ', '.join(missing))
    frame = df[required].copy()
    num = ['anio', 'trimestre', 'mes', 'dia_semana', 'cantidad_vendida',
           'precio_venta_bs', 'lead_time_dias', 'promocion']
    for col in num:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    prob = model.predict_proba(frame)[:, 1]
    out = df.copy()
    out['probabilidad_reposicion'] = np.round(prob, 5)
    out['prediccion_tradicional'] = (prob >= PREDICT_THRESHOLD).astype(int)
    out['prioridad_revision'] = np.select(
        [prob >= .70, prob >= .46, prob >= .20],
        ['Muy alta', 'Alta', 'Media'], default='Baja')
    return out


@lru_cache(maxsize=1)
def model_metrics():
    df = load_sales().iloc[:19700].copy()  # same historical rows as supplied Colab
    model = load_model()
    X = df[list(model.feature_names_in_)]
    y = df.necesita_reposicion.astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=.20, random_state=42, stratify=y)
    pred = model.predict_proba(X_test)[:, 1]
    positive = (pred >= PREDICT_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, positive).ravel()
    fpr, tpr, _ = roc_curve(y_test, pred)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, pred)
    return dict(
        model_name=type(model.named_steps['modelo']).__name__,
        features=len(model.feature_names_in_), baseline=float(y_test.mean()),
        roc=[{'x':float(x),'y':float(y)} for x,y in zip(fpr,tpr)],
        pr=[{'x':float(x),'y':float(y)} for x,y in zip(pr_recall,pr_precision)],
        accuracy=float(accuracy_score(y_test, positive)),
        precision=float(precision_score(y_test, positive, zero_division=0)),
        recall=float(recall_score(y_test, positive, zero_division=0)),
        f1=float(f1_score(y_test, positive, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, pred)),
        average_precision=float(average_precision_score(y_test, pred)),
        n=int(len(y_test)), tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


@lru_cache(maxsize=1)
def model_comparison():
    return pd.read_csv(DATA / 'validacion_grid_bank.csv').sort_values('AP_CV', ascending=False)


def options(df):
    return {key: sorted([str(x) for x in df[key].dropna().unique()])
            for key in ('sucursal', 'producto', 'marca_vehiculo') if key in df.columns}


def subset_sales(df):
    for k in ('sucursal', 'producto', 'marca_vehiculo'):
        value = request.args.get(k, '').strip()
        if value and value != 'Todos' and value in df[k].unique():
            df = df[df[k] == value]
    return df


def chart_series(df, field: str, value_col='cantidad_vendida', agg='sum', limit=12):
    group = df.groupby(field)[value_col].agg(agg).sort_values(ascending=False).head(limit)
    return {'labels': group.index.astype(str).tolist(),
            'values': [float(v) for v in group.values]}


def safe_csv(df, *, separator=','):
    # Avoid spreadsheet formula injection when opening CSV downloads in Excel.
    out = df.copy()
    for col in out.select_dtypes(include=['object', 'string']).columns:
        out[col] = out[col].map(lambda x: "'" + x if isinstance(x, str) and x.startswith(('=', '+', '-', '@')) else x)
    b = io.BytesIO(out.to_csv(index=False, sep=separator).encode('utf-8-sig'))
    b.seek(0)
    return b


def read_uploaded_csv(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError('Selecciona un archivo CSV.')
    if not file_storage.filename.lower().endswith('.csv'):
        raise ValueError('El archivo debe tener extensión .csv.')
    raw = file_storage.read(MAX_SIZE + 1)
    if len(raw) > MAX_SIZE:
        raise ValueError('El archivo excede los 12 MB permitidos.')
    df = None
    for encoding in ('utf-8-sig', 'latin-1'):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine='python', encoding=encoding,
)
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    if df is None:
        raise ValueError('El CSV no se pudo leer. Utiliza UTF-8 y encabezados en la primera fila.')
    if df.empty:
        raise ValueError('El archivo no contiene registros.')
    if len(df) > MAX_ROWS:
        raise ValueError(f'El máximo es {MAX_ROWS:,} registros por archivo.')
    df.columns = [str(c).strip().lstrip('\ufeff') for c in df.columns]
    return df


def upload_path(kind):
    token = session.get(f'{kind}_token', '')
    if not re.fullmatch(r'[a-f0-9]{32}', token):
        return None
    path = UPLOADS / f'{kind}_{token}.csv'
    return path if path.exists() else None


def store_uploaded(kind, df):
    old_path = upload_path(kind)
    if old_path:
        old_path.unlink(missing_ok=True)
    token = uuid4().hex
    path = UPLOADS / f'{kind}_{token}.csv'
    df.to_csv(path, index=False, encoding='utf-8-sig')
    session[f'{kind}_token'] = token


def get_uploaded(kind):
    p = upload_path(kind)
    return pd.read_csv(p, encoding='utf-8-sig', low_memory=False) if p else None


def clean_stock(df):
    aliases = {
        'codigo_producto_simulado': {'codigo_producto_simulado', 'codigo_producto', 'codigo_repuesto', 'codigo', 'sku'},
        'sucursal': {'sucursal', 'sede', 'almacen'},
        'stock_actual': {'stock_actual', 'stock', 'existencias', 'stock_disponible'},
        'punto_reorden': {'punto_reorden', 'punto_de_reorden', 'punto_reposicion', 'stock_minimo', 'minimo'},
        'producto': {'producto', 'descripcion', 'nombre_producto'},
        'lead_time_dias': {'lead_time_dias', 'plazo_dias', 'tiempo_reposicion_dias'}
    }
    names = {normalize_key(c): c for c in df.columns}
    rename = {}
    for target, possibilities in aliases.items():
        for name in possibilities:
            if name in names:
                rename[names[name]] = target
                break
    df = df.rename(columns=rename)
    required = ['codigo_producto_simulado', 'sucursal', 'stock_actual', 'punto_reorden']
    missing = [x for x in required if x not in df.columns]
    if missing:
        raise ValueError('El CSV debe incluir estas columnas: ' + ', '.join(required) + '. Faltan: ' + ', '.join(missing))
    df = df.copy()
    for col in ('codigo_producto_simulado', 'sucursal'):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == '').any():
            raise ValueError(f'La columna {col} tiene valores vacíos.')
        df[col] = df[col].astype(str).str.strip()
    for col in ('stock_actual', 'punto_reorden'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].isna().any() or (df[col] < 0).any():
            raise ValueError(f'{col} debe contener números válidos mayores o iguales a cero.')
        if not np.allclose(df[col], np.round(df[col])):
            raise ValueError(f'{col} debe contener unidades enteras.')
        df[col] = df[col].astype(int)
    if df.duplicated(['codigo_producto_simulado', 'sucursal']).any():
        raise ValueError('El CSV repite código de repuesto y sucursal. Agrega una fila por combinación.')
    if 'lead_time_dias' in df.columns:
        df['lead_time_dias'] = pd.to_numeric(df['lead_time_dias'], errors='coerce')
    return df


def enrich_stock(df):
    sale = load_sales()
    catalog = sale.groupby(['codigo_producto_simulado', 'sucursal'], as_index=False).agg(
        nombre_catalogo=('producto', 'first'),
        unidades_historicas=('cantidad_vendida', 'sum'),
        ultima_venta_simulada=('fecha', 'max'))
    view = df.merge(catalog, on=['codigo_producto_simulado', 'sucursal'], how='left')
    if 'producto' not in view:
        view['producto'] = view['nombre_catalogo'].fillna('Sin correspondencia en la base')
    else:
        view['producto'] = view['producto'].fillna(view['nombre_catalogo']).fillna('Sin correspondencia')
    view['alerta_stock'] = (view.stock_actual <= view.punto_reorden).astype(int)
    view['brecha_hasta_reorden'] = (view.punto_reorden - view.stock_actual).clip(lower=0).astype(int)
    view['estado'] = np.where(view['alerta_stock'] == 1,
                              'Revisar reposición', 'Stock por encima del mínimo')
    return view.sort_values(['alerta_stock', 'brecha_hasta_reorden'], ascending=False)


@app.errorhandler(413)
def too_large(_):
    flash('El archivo es demasiado grande (máximo 12 MB).', 'error')
    return redirect(request.referrer or url_for('stock')), 413


@app.get('/')
def home():
    return redirect(url_for('analitica'))


@app.get('/analitica')
def analitica():
    base = load_sales()
    df = subset_sales(base)
    monthly = df.groupby('periodo').agg(unidades=('cantidad_vendida', 'sum'),
                                        ventas=('importe_venta_bs', 'sum'),
                                        alertas=('necesita_reposicion', 'sum')).reset_index()
    charts = {
        'monthly': {'labels': monthly.periodo.tolist(),
                    'sales': monthly.ventas.round(2).tolist(),
                    'alerts': monthly.alertas.tolist()},
        'products': chart_series(df, 'producto'),
        'branches': chart_series(df, 'sucursal'),
    }
    kpis = {'registros': len(df), 'unidades': int(df.cantidad_vendida.sum()),
            'ventas': float(df.importe_venta_bs.sum()),
            'alertas': int(df.necesita_reposicion.sum()),
            'porcentaje': float(df.necesita_reposicion.mean() * 100) if len(df) else 0}
    top = df.groupby('producto', as_index=False).agg(
        unidades=('cantidad_vendida', 'sum'),
        alertas=('necesita_reposicion', 'sum'),
        registros=('necesita_reposicion', 'count'))
    top['tasa'] = (100 * top.alertas / top.registros.replace(0, np.nan)).fillna(0)
    top = top.sort_values(['tasa', 'alertas'], ascending=False).to_dict('records')
    inventory = get_uploaded('stock')
    stock_summary = None
    if inventory is not None:
        stock_view = enrich_stock(inventory)
        stock_summary = {
            'total': len(stock_view),
            'agotados': int((stock_view.stock_actual == 0).sum()),
            'alertas': int(stock_view.alerta_stock.sum()),
            'sin_alerta': int((stock_view.alerta_stock == 0).sum()),
            'simulado': bool(session.get('stock_simulated', False))}
    return render_template('analitica.html', page='analitica', charts=charts,
                           kpis=kpis, top=top, opts=options(base),
                           stock_summary=stock_summary, title='Resumen ejecutivo')


@app.get('/datos')
def datos():
    df = subset_sales(load_sales())
    cols = ['id_venta', 'fecha', 'producto', 'marca_vehiculo', 'sucursal', 'canal_venta',
            'cantidad_vendida', 'precio_venta_bs', 'importe_venta_bs', 'necesita_reposicion']
    q = request.args.get('q', '').strip()[:80]
    if q:
        mask = pd.Series(False, index=df.index)
        for c in ('id_venta', 'producto', 'marca_vehiculo', 'sucursal', 'codigo_producto_simulado'):
            mask = mask | df[c].astype(str).str.contains(re.escape(q), case=False, na=False)
        df = df[mask]
    page_no = max(1, min(10000, request.args.get('p', 1, type=int)))
    total = len(df)
    records = df[cols].iloc[(page_no-1)*40:page_no*40].fillna('—').to_dict('records')
    return render_template('datos.html', page='datos', title='Presentación de datos',
                           records=records, cols=cols, total=total, page_no=page_no,
                           pages=max(1, (total+39)//40), opts=options(load_sales()), q=q)


@app.get('/exploracion')
def exploracion():
    df = load_sales()
    types = [{'campo': c, 'tipo': str(df[c].dtype), 'nulos': int(df[c].isna().sum()),
              'distintos': int(df[c].nunique(dropna=True)), 'rol': ('Objetivo' if c=='necesita_reposicion' else 'Excluida del ML' if c in EXCLUDE_COLS else 'Predictora candidata')} for c in df.columns if c != 'periodo']
    numeric = df.select_dtypes(include=np.number).drop(columns=['id_venta'], errors='ignore')
    describe = numeric.describe().loc[['mean', 'std', 'min', '50%', 'max']].round(2)
    return render_template('exploracion.html', page='exploracion', title='Exploración de información',
                           rows=len(df), columns=len(df.columns)-1,
                           missing=int(df.drop(columns=['periodo']).isna().sum().sum()), completeness=100*(1-df.drop(columns=['periodo']).isna().sum().sum()/max(1,df.drop(columns=['periodo']).size)), duplicate_ids=int(df.id_venta.duplicated().sum()), duplicates=int(df.drop(columns=['periodo']).duplicated().sum()),
                           types=types, numerical=describe.to_dict('index'), numeric_cols=describe.columns.tolist())


@app.get('/eda')
def eda():
    df = subset_sales(load_sales())
    rates = df.groupby('producto')['necesita_reposicion'].mean().sort_values(ascending=False)
    monthly = df.groupby('periodo').cantidad_vendida.sum()
    counts = df.cantidad_vendida.value_counts().sort_index()
    branches = df.groupby('sucursal').agg(unidades=('cantidad_vendida', 'sum'), alertas=('necesita_reposicion', 'sum'))
    target = df.necesita_reposicion.value_counts().reindex([0,1],fill_value=0)
    channel = df.groupby('canal_venta').necesita_reposicion.agg(['mean','count']).sort_values('mean',ascending=False)
    charts = {
        'target': {'labels':['Sin alerta','Con alerta'],'values':target.tolist()},
        'channels': {'labels':channel.index.tolist(),'values':(channel['mean']*100).round(2).tolist(),'counts':channel['count'].tolist()},
        'rates': {'labels': rates.index.tolist(), 'values': (rates.values*100).round(2).tolist()},
        'monthly': {'labels': monthly.index.tolist(), 'values': monthly.tolist()},
        'quantities': {'labels': counts.index.astype(str).tolist(), 'values': counts.tolist()},
        'branches': {'labels': branches.index.tolist(), 'units': branches.unidades.tolist(),
                     'alerts': branches.alertas.tolist()}
    }
    return render_template('eda.html', page='eda', charts=charts, title='Análisis EDA',
                           opts=options(load_sales()), rows=len(df), alert_rate=df.necesita_reposicion.mean()*100 if len(df) else 0)


@app.get('/modelo')
def modelo():
    uploaded = get_uploaded('modelo')
    metrics = None
    error_model = None
    try:
        metrics = model_metrics()
    except Exception as exc:
        error_model = f'No se pudo cargar o evaluar el modelo: {exc}'
    try:
        comp = model_comparison()
    except (OSError, KeyError, ValueError):
        comp = pd.DataFrame(columns=['Modelo','AP_CV'])
    priorities = {p: int((uploaded['prioridad_revision'] == p).sum()) if uploaded is not None else 0
                  for p in ('Muy alta','Alta','Media','Baja')}
    if uploaded is not None:
        preview_cols = [c for c in ('id_venta', 'producto', 'marca_vehiculo', 'sucursal',
                                    'probabilidad_reposicion', 'prediccion_tradicional', 'prioridad_revision') if c in uploaded]
        preview = uploaded.sort_values('probabilidad_reposicion', ascending=False)[preview_cols].head(40).to_dict('records')
    else:
        preview = []
    return render_template('modelo.html', page='modelo', title='Modelo de predicción',
                           metrics=metrics, error_model=error_model, comp=comp.to_dict('records'),
                           comparison={'labels': comp.Modelo.tolist(), 'values': (comp.AP_CV * 100).round(2).tolist(), 'roc': metrics['roc'] if metrics else [], 'pr': metrics['pr'] if metrics else [], 'baseline': metrics['baseline'] if metrics else 0, 'priorities': priorities}, priorities=priorities,
                           uploaded=uploaded is not None, count=len(uploaded) if uploaded is not None else 0,
                           positive=int(uploaded.prediccion_tradicional.sum()) if uploaded is not None else 0,
                           preview=preview)


@app.post('/modelo/subir')
def modelo_subir():
    verify_post()
    try:
        df = read_uploaded_csv(request.files.get('csv_file'))
        # Target is never used for prediction, even if a labelled file is uploaded.
        df = df.drop(columns=['necesita_reposicion'], errors='ignore')
        if 'probabilidad_reposicion' in df:
            df = df.drop(columns=['probabilidad_reposicion', 'prediccion_tradicional', 'prioridad_revision'], errors='ignore')
        result = predict_df(df)
        store_uploaded('modelo', result)
        flash(f'{len(result):,} registros clasificados correctamente. Los resultados son de demostración.', 'success')
    except (ValueError, KeyError, OSError) as e:
        flash(str(e), 'error')
    except Exception as e:
        app.logger.exception('Fallo la prediccion')
        flash(f'No se pudo ejecutar el modelo: {e}', 'error')
    return redirect(url_for('modelo'))


@app.post('/modelo/limpiar')
def modelo_limpiar():
    verify_post()
    p=upload_path('modelo')
    if p: p.unlink(missing_ok=True)
    session.pop('modelo_token', None)
    flash('Se borraron los resultados de la sesión.', 'success')
    return redirect(url_for('modelo'))


@app.get('/stock')
def stock():
    file = get_uploaded('stock')
    if file is None:
        return render_template('stock.html', page='stock', title='Stock actual y reposición',
                               loaded=False, data=[], stats={}, by_branch={}, simulated=False)
    enriched = enrich_stock(file)
    stock_alerts = enriched[enriched.alerta_stock == 1]
    enriched = enriched.assign(nivel=np.select(
        [enriched.stock_actual.eq(0), enriched.stock_actual.lt(enriched.punto_reorden), enriched.stock_actual.eq(enriched.punto_reorden)],
        ['Agotado','Bajo mínimo','En mínimo'], default='Sobre mínimo'))
    stock_levels = {str(k):int(v) for k,v in enriched.nivel.value_counts().items()}
    selected_branch = request.args.get('sucursal','')
    selected_level = request.args.get('nivel','')
    search = request.args.get('q','').strip()[:80]
    visible = enriched
    if selected_branch:
        visible = visible[visible.sucursal.eq(selected_branch)]
    if selected_level:
        visible = visible[visible.nivel.eq(selected_level)]
    if search:
        visible = visible[visible.codigo_producto_simulado.astype(str).str.contains(search,case=False,regex=False) | visible.producto.astype(str).str.contains(search,case=False,regex=False)]
    visible = visible.sort_values(['stock_actual','brecha_hasta_reorden'],ascending=[True,False])
    visible = visible.sort_values('nivel',key=lambda c:c.map({'Agotado':0,'Bajo mínimo':1,'En mínimo':2,'Sobre mínimo':3}),kind='stable')
    total_visible = len(visible)
    stats = {'registros': len(enriched), 'unidades': int(enriched.stock_actual.sum()),
             'alertas': len(stock_alerts), 'brecha': int(enriched.brecha_hasta_reorden.sum()),
             'desconocidos': int(enriched.nombre_catalogo.isna().sum())}
    by_branch = enriched.groupby('sucursal').agg(total=('codigo_producto_simulado', 'size'),
                                                alertas=('alerta_stock', 'sum')).reset_index()
    simulated = bool(session.get('stock_simulated', False))
    return render_template('stock.html', page='stock', title='Stock actual y reposición',
                           loaded=True, data=visible.head(120).fillna('—').to_dict('records'), stock_levels=stock_levels, stock_branches=sorted(enriched.sucursal.unique().tolist()), total_visible=total_visible,
                           stats=stats, by_branch=by_branch.to_dict('records'), simulated=simulated)


@app.post('/stock/subir')
def stock_subir():
    verify_post()
    try:
        df = clean_stock(read_uploaded_csv(request.files.get('csv_file')))
        store_uploaded('stock', df)
        session['stock_simulated'] = False
        flash(f'Inventario cargado y validado: {len(df):,} filas.', 'success')
    except (ValueError, KeyError) as e:
        flash(str(e), 'error')
    return redirect(url_for('stock'))


@app.post('/stock/ejemplo')
def stock_ejemplo():
    verify_post()
    df = clean_stock(pd.read_csv(DATA/'MAZA_STOCK_EJEMPLO_SIMULADO.csv', encoding='utf-8-sig'))
    store_uploaded('stock', df)
    session['stock_simulated'] = True
    flash('Ejemplo SIMULADO cargado; no corresponde al stock real de MAZA.', 'warning')
    return redirect(url_for('stock'))


@app.post('/stock/limpiar')
def stock_limpiar():
    verify_post()
    p = upload_path('stock')
    if p: p.unlink(missing_ok=True)
    session.pop('stock_token', None)
    session.pop('stock_simulated', None)
    flash('Inventario quitado de la sesión.', 'success')
    return redirect(url_for('stock'))


@app.get('/reportes')
def reportes():
    uploaded = get_uploaded('stock')
    predictions = get_uploaded('modelo')
    metric = None
    try: metric = model_metrics()
    except Exception: pass
    return render_template('reportes.html', page='reportes', title='Reportes y descargas',
                           stock_loaded=uploaded is not None, stock_rows=len(uploaded) if uploaded is not None else 0,
                           metrics=metric, predictions_loaded=predictions is not None)


@app.get('/descarga/plantilla-stock')
def plantilla_stock():
    return send_file(DATA/'MAZA_PLANTILLA_STOCK_ACTUAL.csv', as_attachment=True,
                     download_name='MAZA_PLANTILLA_STOCK_ACTUAL.csv')


@app.get('/descarga/stock-ejemplo')
def ejemplo_stock():
    return send_file(DATA/'MAZA_STOCK_EJEMPLO_SIMULADO.csv', as_attachment=True,
                     download_name='MAZA_STOCK_EJEMPLO_SIMULADO.csv')


@app.get('/descarga/stock-analizado')
def descarga_stock():
    df = get_uploaded('stock')
    if df is None: abort(404, 'Debes subir primero un CSV de stock.')
    view = enrich_stock(df)
    return send_file(safe_csv(view, separator=';'), mimetype='text/csv', as_attachment=True,
                     download_name='MAZA_analisis_stock_actual.csv')


@app.get('/descarga/predicciones')
def descarga_predicciones():
    df = get_uploaded('modelo')
    if df is None: abort(404, 'Debes clasificar primero un CSV.')
    return send_file(safe_csv(df), mimetype='text/csv', as_attachment=True,
                     download_name='MAZA_predicciones_clasificacion.csv')


@app.get('/descarga/ventas')
def descarga_ventas():
    df = subset_sales(load_sales()).drop(columns=['periodo'], errors='ignore')
    return send_file(safe_csv(df), mimetype='text/csv', as_attachment=True,
                     download_name='MAZA_ventas_filtradas.csv')


@app.get('/descarga/reporte.pdf')
def descarga_reporte_pdf():
    from datetime import timezone, timedelta
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, TableStyle

    sales = load_sales()
    stock = get_uploaded('stock')
    stock_view = enrich_stock(stock) if stock is not None else None
    buffer = io.BytesIO()
    pdf = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.65 * cm,
                            rightMargin=1.65 * cm, topMargin=1.55 * cm,
                            bottomMargin=1.65 * cm, title='Resumen ejecutivo de inventario MAZA')
    red = colors.HexColor('#a51d35')
    ink = colors.HexColor('#22252e')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('ExecutiveTitle', parent=styles['Heading1'], fontSize=23,
                              leading=27, textColor=ink, spaceAfter=9))
    styles.add(ParagraphStyle('ExecutiveText', parent=styles['Normal'], fontSize=10,
                              leading=14, spaceAfter=8, textColor=ink))
    styles.add(ParagraphStyle('ExecutiveCell', parent=styles['Normal'], fontSize=8.8,
                              leading=11.5, textColor=ink, splitLongWords=1))
    styles.add(ParagraphStyle('ExecutiveHeader', parent=styles['ExecutiveCell'],
                              fontName='Helvetica-Bold', textColor=colors.white))
    styles['Heading2'].textColor = red

    def paragraph(value, style='ExecutiveText'):
        return Paragraph(escape(str(value)), styles[style])

    def number(value):
        return f'{int(value):,}'.replace(',', '.')

    def percentage(fraction):
        return f'{fraction * 100:.1f}'.replace('.', ',') + ' %'

    def table(headings, rows, proportions):
        cells = [[paragraph(value, 'ExecutiveHeader') for value in headings]]
        cells.extend([paragraph(value, 'ExecutiveCell') for value in row] for row in rows)
        result = LongTable(cells, colWidths=[pdf.width * width for width in proportions],
                           repeatRows=1, hAlign='LEFT')
        result.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), ink),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f7')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#e1e3e8')),
        ]))
        return result

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(ink)
        canvas.drawString(document.leftMargin, 21, 'Distribuidora MAZA  |  Resumen ejecutivo')
        canvas.drawRightString(A4[0] - document.rightMargin, 21, f'Página {document.page}')
        canvas.restoreState()

    stamp = datetime.now(timezone(timedelta(hours=-4))).strftime('%d/%m/%Y %H:%M')
    content = [
        paragraph('Resumen ejecutivo de inventario', 'ExecutiveTitle'),
        paragraph(f'Distribuidora MAZA  |  {stamp} (hora de Bolivia)'),
    ]
    if stock_view is None:
        content.append(paragraph('No hay un archivo de existencias cargado en esta sesión. '
                                 'Cargue el inventario vigente en Control de stock y vuelva a descargar este reporte.'))
    else:
        pending = stock_view.loc[stock_view['alerta_stock'].eq(1)]
        source = ('Ejemplo de inventario simulado. Use estas cifras solo para la demostración.'
                  if session.get('stock_simulated') else
                  'Inventario del archivo cargado en esta sesión. Confirme que las existencias estén actualizadas.')
        stock_rows = [
            ('Registros de inventario', number(len(stock_view)), 'Cada fila corresponde a un código de repuesto y una sucursal.'),
            ('Casos para revisar', number(len(pending)), 'Registros con existencias iguales o inferiores a su mínimo.'),
            ('Registros sin existencias', number(stock_view.stock_actual.eq(0).sum()), 'Casos en los que el archivo reporta cero unidades.'),
            ('Brecha total al mínimo', number(pending.brecha_hasta_reorden.sum()), 'Unidades necesarias para alcanzar los mínimos registrados. Sirve de referencia para la revisión.'),
        ]
        content.extend([
            paragraph('Existencias que requieren atención', 'Heading2'),
            paragraph(source),
            table(['Indicador', 'Total', 'Cómo interpretarlo'], stock_rows, [.28, .12, .60]),
            paragraph('Verifique el conteo y los pedidos pendientes antes de comprar. '
                      'Empiece por los repuestos agotados y después revise las mayores brechas.'),
        ])

    content.extend([
        paragraph('Historial de ventas simulado', 'Heading2'),
        table(['Indicador', 'Total', 'Cómo interpretarlo'], [
            ('Ventas históricas', number(len(sales)), 'Operaciones incluidas en la base académica. Una venta puede contener varias unidades.'),
            ('Unidades vendidas', number(sales.cantidad_vendida.sum()), 'Cantidad acumulada en las operaciones de la base simulada.'),
            ('Ventas con alerta', number(sales.necesita_reposicion.sum()), 'Ventas simuladas tras las cuales el stock quedó en el mínimo o por debajo. Un mismo repuesto puede aparecer en varias ventas.'),
        ], [.28, .12, .60]),
    ])

    if stock_view is not None:
        content.append(paragraph('Lista de repuestos para revisar', 'Heading2'))
        if pending.empty:
            content.append(paragraph('Todos los registros del archivo tienen existencias por encima de su mínimo.'))
        else:
            visible = pending.assign(agotado=pending.stock_actual.eq(0)).sort_values(
                ['agotado', 'brecha_hasta_reorden', 'stock_actual'],
                ascending=[False, False, True]).head(18)
            content.extend([
                paragraph(f'Se muestran {len(visible)} de {len(pending)} casos. Para consultar todos los registros, use la descarga CSV de Control de stock.'),
                table(['Código de repuesto', 'Sucursal', 'Stock', 'Mínimo', 'Brecha'], [
                    (row.codigo_producto_simulado, row.sucursal, number(row.stock_actual),
                     number(row.punto_reorden), number(row.brecha_hasta_reorden))
                    for row in visible.itertuples(index=False)
                ], [.31, .27, .14, .14, .14]),
                paragraph('Qué significa cada columna', 'Heading2'),
                table(['Columna', 'Para qué sirve'], [
                    ('Código de repuesto', 'Identifica el artículo exacto que debe buscar en el catálogo o en el sistema de inventario.'),
                    ('Sucursal', 'Indica dónde comprobar el conteo. Un mismo repuesto puede tener una situación distinta en otra sucursal.'),
                    ('Stock', 'Unidades disponibles según el archivo cargado. Si el valor es cero, el archivo reporta agotamiento.'),
                    ('Mínimo', 'Nivel de existencias que activa una revisión. La alerta se activa al llegar a ese nivel o quedar por debajo.'),
                    ('Brecha', 'Unidades que faltan para llegar al mínimo. Si el stock es 5 y el mínimo es 8, la brecha es 3. Si el stock es 8, la brecha es 0 y el caso sigue en revisión.'),
                ], [.25, .75]),
            ])

    content.extend([
        paragraph('Cómo usar las alertas del modelo', 'Heading2'),
        paragraph('El modelo de Predicción de reposición prioriza ventas ya registradas para revisión. '
                  'El semáforo de existencias se calcula directamente con el stock y el mínimo del archivo. '
                  'Para decidir una compra, compruebe el conteo, los pedidos en camino, el plazo del proveedor y las ventas recientes.'),
    ])
    try:
        metrics = model_metrics()
    except Exception:
        app.logger.exception('No se pudieron calcular las métricas para el resumen ejecutivo')
        content.append(paragraph('Métricas de la prueba del modelo no disponibles en este momento.'))
    else:
        name = {'RandomForestClassifier': 'Random Forest'}.get(metrics['model_name'], metrics['model_name'])
        content.extend([
            paragraph(f'Modelo evaluado: {name}. Resultados de la prueba con ventas simuladas.'),
            table(['Indicador', 'Resultado', 'Qué significa para la revisión'], [
                ('Precisión de alertas', percentage(metrics['precision']), 'De cada 100 avisos del modelo, aproximadamente esta cantidad coincidió con una alerta observada en la prueba.'),
                ('Alertas detectadas', percentage(metrics['recall']), 'De cada 100 alertas observadas en la prueba, aproximadamente esta cantidad fue detectada por el modelo.'),
                ('Average Precision (AP)', f'{metrics["average_precision"]:.3f}'.replace('.', ','), 'Resume, en una escala de 0 a 1, qué tan bien ordena el modelo los casos con alerta.'),
            ], [.28, .14, .58]),
        ])
    pdf.build(content, onFirstPage=footer, onLaterPages=footer)
    buffer.seek(0)
    return send_file(buffer, mimetype='application/pdf', as_attachment=True,
                     download_name='MAZA_reporte_ejecutivo.pdf')


if __name__ == '__main__':
    ## print('\nMAZA Intelligence -> http://127.0.0.1:5000\n')
    ##app.run(host='127.0.0.1', port=int(os.environ.get('PORT','5000')),debug=False)

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        debug=False
    )
