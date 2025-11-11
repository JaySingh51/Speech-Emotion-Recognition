"""
Test emotion detection via the web API (if server is running)
Usage: python test_via_api.py <audio_file_path>
"""

import sys
import requests
import os

def test_via_api(audio_path):
    """Test emotion detection via Flask API."""
    url = "http://localhost:5000/predict"
    
    if not os.path.exists(audio_path):
        print(f"Error: File '{audio_path}' not found!")
        return
    
    print(f"Testing: {os.path.basename(audio_path)}")
    print("Sending to web API...")
    
    try:
        with open(audio_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(url, files=files, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            
            print("\n" + "="*70)
            print("EMOTION DETECTION RESULTS")
            print("="*70)
            print(f"\nFile: {os.path.basename(audio_path)}")
            print(f"\n{'='*70}")
            print(f"PREDICTED EMOTION: {data['emotion'].upper()}")
            print(f"CONFIDENCE: {data['confidence_percent']:.2f}%")
            print(f"{'='*70}")
            
            print("\nAll Predictions (sorted by confidence):")
            print("-"*70)
            
            sorted_predictions = sorted(
                data['all_predictions'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            for i, (label, prob) in enumerate(sorted_predictions, 1):
                bar_length = int(prob * 50)
                bar = "█" * bar_length
                marker = ">>>" if i == 1 else "   "
                print(f"{marker} {label:20s} {prob*100:6.2f}% [{bar}]")
            
            print("="*70 + "\n")
        else:
            error_data = response.json()
            print(f"Error: {error_data.get('error', 'Unknown error')}")
            
    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to server.")
        print("Make sure the Flask server is running:")
        print("  python app.py")
        print("\nOr use the Jupyter notebook instead:")
        print("  jupyter notebook")
        print("  Then open: final_results_gender_test.ipynb")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_via_api.py <audio_file_path>")
        print("\nExample:")
        print('  python test_via_api.py "C:\\Users\\shrin\\Music\\song.mp3"')
        sys.exit(1)
    
    test_via_api(sys.argv[1])

