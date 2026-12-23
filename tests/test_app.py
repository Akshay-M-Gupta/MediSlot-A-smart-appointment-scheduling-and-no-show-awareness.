import unittest
from app import app
from analysisapp.dataset import generate
from analysisapp.ml import study
class AppTests(unittest.TestCase):
    def setUp(self):self.c=app.test_client();self.payload=dict(lead_days=14,prior_missed_demo=0,reminder=1,morning=1,weekday=0)
    def test_home(self):
        r=self.c.get('/');self.assertEqual(r.status_code,200);self.assertIn(b'Flask',r.data);self.assertIn(b'REST API',r.data)
    def test_static(self):self.assertEqual(self.c.get('/static/app.js').status_code,200)
    def test_health(self):self.assertEqual(self.c.get('/health/').json,{'status':'ok'})
    def test_predict(self):
        r=self.c.post('/api/v1/predict',json=self.payload);self.assertEqual(r.status_code,200);self.assertTrue(0<=r.json['score']<=100);self.assertEqual(r.json['dataset'],'synthetic')
    def test_invalid(self):
        for payload in [{},dict(self.payload,lead_days=-1),dict(self.payload,reminder=True),dict(self.payload,weekday=9),dict(self.payload,lead_days='14'),dict(self.payload,patient='name')]:
            self.assertEqual(self.c.post('/api/v1/predict',json=payload).status_code,400)
    def test_content_type(self):self.assertEqual(self.c.post('/api/v1/predict',data='x').status_code,415)
    def test_models(self):
        r=self.c.get('/api/v1/models');self.assertEqual(r.json['split']['total'],1200);self.assertEqual(len(r.json['metrics']),3)
    def test_reproducible(self):self.assertEqual(generate(),generate())
    def test_headers(self):self.assertEqual(self.c.get('/').headers['X-Frame-Options'],'DENY')
