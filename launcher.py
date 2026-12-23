import sys,threading,webbrowser,json,urllib.request
from waitress import create_server
from app import app
def main():
    server=create_server(app,host='127.0.0.1',port=0,threads=2)
    url='http://127.0.0.1:%s/' % server.effective_port
    if '--smoke-test' in sys.argv:
        t=threading.Thread(target=server.run,daemon=True);t.start()
        try:
            for path in ['','health/','static/app.css','static/app.js','api/v1/models']:
                with urllib.request.urlopen(url+path,timeout=60) as res:assert res.status==200
            data=dict(lead_days=14,prior_missed_demo=0,reminder=1,morning=1,weekday=0)
            req=urllib.request.Request(url+'api/v1/predict',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'},method='POST')
            with urllib.request.urlopen(req,timeout=60) as res:assert res.status==200 and 'score' in json.load(res)
            print('Application smoke test passed')
        finally:server.close()
        return
    print('Open '+url+' — keep this window open. Press Ctrl+C to exit.')
    threading.Timer(.5,webbrowser.open,args=(url,)).start()
    try: server.run()
    except KeyboardInterrupt:pass
    finally:server.close()
if __name__=='__main__':main()
