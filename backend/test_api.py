import unittest
import json
from app import app

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_health_check(self):
        response = self.app.get('/api/health')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'healthy')
        self.assertTrue(data['api_ready'])

    def test_generate_drugs_valid_input(self):
        payload = {'description': 'pain relief drug'}
        response = self.app.post('/api/generate-drugs',
                                data=json.dumps(payload),
                                content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('molecules', data)
        self.assertIn('constraints', data)
        # Check that molecules is a list
        self.assertIsInstance(data['molecules'], list)
        # If molecules are generated, check structure
        if data['molecules']:
            mol = data['molecules'][0]
            self.assertIn('smiles', mol)
            self.assertIn('molecular_weight', mol)

    def test_generate_drugs_empty_description(self):
        payload = {'description': ''}
        response = self.app.post('/api/generate-drugs',
                                data=json.dumps(payload),
                                content_type='application/json')
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn('error', data)

    def test_generate_drugs_invalid_description(self):
        payload = {'description': 'random text not medical'}
        response = self.app.post('/api/generate-drugs',
                                data=json.dumps(payload),
                                content_type='application/json')
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn('error', data)

if __name__ == '__main__':
    unittest.main()
