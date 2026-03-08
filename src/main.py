import os
from downloader import Downloader
from processor import Processor
from analyzer import Analyzer

def main():
    # Define paths
    raw_data_path = os.path.join('data', 'raw')
    processed_data_path = os.path.join('data', 'processed')

    # Initialize components
    downloader = Downloader()
    processor = Processor()
    analyzer = Analyzer()

    # Download historical stock data
    downloader.download_data()
    downloader.save_data(raw_data_path)

    # Process the downloaded data
    processor.process_data(raw_data_path, processed_data_path)

    # Analyze the processed data
    analysis_results = analyzer.analyze_data(processed_data_path)
    analyzer.generate_report(analysis_results)

if __name__ == "__main__":
    main()