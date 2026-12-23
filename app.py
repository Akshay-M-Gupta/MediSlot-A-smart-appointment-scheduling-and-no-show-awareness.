from flask import Flask, jsonify, render_template, request
from pathlib import Path
import sys
from analysisapp.ml import study, predict
ROOT=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
app=Flask(__name__,template_folder=str(ROOT/'templates'),static_folder=str(ROOT/'static'))
app.config.update(MAX_CONTENT_LENGTH=16384, DEBUG=False)
FIELDS={'lead_days':(0,90),'prior_missed_demo':(0,4),'reminder':(0,1),'morning':(0,1),'weekday':(0,4)}
WARNING='Educational simulation only. Never use this score to cancel, deprioritize, deny or overbook a real appointment.'
@app.after_request
def security_headers(response):
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['X-Frame-Options']='DENY'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['Content-Security-Policy']="default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    if request.path.startswith('/api/'):response.headers['Cache-Control']='no-store'
    return response
@app.get('/')
def index():
    _,winner,scores,counts=study()
    return render_template('index.html',winner=winner,scores=scores,counts=counts,warning=WARNING)
@app.get('/health/')
def health():
    return jsonify(status='ok')
@app.get('/api/v1/models')
def models():
    _,winner,scores,counts=study()
    return jsonify(dataset='synthetic',selected_model=winner,metrics=scores,split=counts,warning=WARNING)
@app.post('/api/v1/predict')
def prediction():
    if not request.is_json:
        return jsonify(error='Content-Type must be application/json'),415
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict):
        return jsonify(error='Expected a JSON object'),400
    if set(payload)!=set(FIELDS):
        return jsonify(error='Provide exactly these fields: '+', '.join(FIELDS)),400
    for key,(lo,hi) in FIELDS.items():
        value=payload[key]
        if type(value) is not int or not lo<=value<=hi:
            return jsonify(error=f'{key} must be an integer from {lo} to {hi}'),400
    result=predict([payload[k] for k in FIELDS])
    return jsonify(**result,dataset='synthetic',warning=WARNING,interpretation='Higher synthetic no-show score' if result['label'] else 'Lower synthetic no-show score')
@app.errorhandler(413)
def too_large(_):
    return jsonify(error='Request exceeds 16 KiB'),413
if __name__=='__main__':
    from waitress import serve
    serve(app,host='127.0.0.1',port=8000,threads=2)
