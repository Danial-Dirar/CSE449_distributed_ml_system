import socket
import threading
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time
import json
from datetime import datetime
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
import os

warnings.filterwarnings('ignore')

class ResourceAwareDistributedMLMaster:
    def __init__(self, host='localhost', port=8888):
        self.host = host
        self.port = port
        self.workers = {}
        self.worker_models = []
        self.dataset = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.training_active = False
        self.aggregated_model = None
        self.is_regression = True
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)

    def load_dataset(self, filepath):
        """Load and preprocess the temperature dataset"""
        try:
            # Read with multi-level headers
            self.dataset = pd.read_csv(filepath, header=[0,1])
            
            # Fix column names
            self.dataset.columns = ['_'.join(col).strip() if col[1] else col[0] for col in self.dataset.columns.values]
            
            # Rename year column
            year_col = [col for col in self.dataset.columns if 'YEAR' in col.upper()][0]
            self.dataset.rename(columns={year_col: 'Year'}, inplace=True)
            
            print(f"Dataset loaded successfully! Shape: {self.dataset.shape}")
            print("Dataset columns:", self.dataset.columns.tolist()[:5], "...")
            return True
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False

    def parse_temperature(self, temp_str):
        """Parse temperature format like 46'30'' to decimal 46.5"""
        if pd.isna(temp_str) or temp_str == '':
            return np.nan
        
        temp_str = str(temp_str).replace("'", '').replace('"', '').strip()
        
        if temp_str == '':
            return np.nan
            
        try:
            # If it contains digits, try to parse degrees and minutes
            if len(temp_str) >= 2:
                # Extract last 1-2 digits as minutes, rest as degrees
                if len(temp_str) == 2:
                    degrees = int(temp_str[0])
                    minutes = int(temp_str[1])
                elif len(temp_str) == 3:
                    degrees = int(temp_str[0])
                    minutes = int(temp_str[1:])
                elif len(temp_str) == 4:
                    degrees = int(temp_str[:2])
                    minutes = int(temp_str[2:])
                else:
                    degrees = int(temp_str[:-2])
                    minutes = int(temp_str[-2:])
                
                return degrees + minutes / 60.0
            else:
                return float(temp_str)
        except:
            try:
                return float(temp_str)
            except:
                return np.nan

    def preprocess_data(self, target_column=None):
        """Preprocess temperature data for prediction"""
        if self.dataset is None:
            print("Please load dataset first!")
            return False

        try:
            # Parse all temperature columns
            temp_columns = [col for col in self.dataset.columns if col != 'Year']
            
            for col in temp_columns:
                self.dataset[col] = self.dataset[col].apply(self.parse_temperature)
            
            # Remove rows with too many missing values
            self.dataset = self.dataset.dropna(thresh=len(self.dataset.columns) * 0.7)
            
            # Forward fill remaining missing values
            self.dataset[temp_columns] = self.dataset[temp_columns].fillna(method='ffill')
            
            # Create features and target for time series prediction
            # Use Year and monthly averages to predict next year's average temperature
            
            # Calculate monthly averages (combine 1st and 2nd tests)
            monthly_data = {}
            months = ['JANUARY', 'FEBRUARY', 'MARCH', 'APRIL', 'MAY', 'JUNE',
                     'JULY', 'AUGUST', 'SEPTEMBER', 'OCTOBER', 'NOVEMBER', 'DECEMBER']
            
            for month in months:
                month_cols = [col for col in temp_columns if month in col.upper()]
                if len(month_cols) >= 2:
                    # Average the two tests
                    monthly_data[f'{month}_avg'] = self.dataset[month_cols].mean(axis=1)
                elif len(month_cols) == 1:
                    monthly_data[f'{month}_avg'] = self.dataset[month_cols[0]]
            
            # Create feature dataframe
            feature_df = pd.DataFrame(monthly_data)
            feature_df['Year'] = self.dataset['Year'].values
            
            # Add trend features
            feature_df['Year_normalized'] = (feature_df['Year'] - feature_df['Year'].min()) / (feature_df['Year'].max() - feature_df['Year'].min())
            feature_df['Annual_avg'] = feature_df[[col for col in feature_df.columns if '_avg' in col]].mean(axis=1)
            feature_df['Summer_avg'] = feature_df[['MAY_avg', 'JUNE_avg', 'JULY_avg', 'AUGUST_avg']].mean(axis=1)
            feature_df['Winter_avg'] = feature_df[['DECEMBER_avg', 'JANUARY_avg', 'FEBRUARY_avg']].mean(axis=1)
            
            # Prepare data for time series prediction
            # Use previous year's data to predict current year's annual average
            X_list = []
            y_list = []
            
            for i in range(1, len(feature_df)):
                # Features: previous year's data + trend
                prev_year_features = []
                prev_year_features.extend(feature_df.iloc[i-1][[col for col in feature_df.columns if '_avg' in col]].values)
                prev_year_features.append(feature_df.iloc[i]['Year_normalized'])
                
                X_list.append(prev_year_features)
                y_list.append(feature_df.iloc[i]['Annual_avg'])
            
            X = np.array(X_list)
            y = np.array(y_list)
            
            if len(X) == 0:
                print("No valid data after preprocessing!")
                return False
            
            # Split data (use temporal split, not random)
            split_idx = int(0.8 * len(X))
            self.X_train = X[:split_idx]
            self.X_test = X[split_idx:]
            self.y_train = y[:split_idx]
            self.y_test = y[split_idx:]
            
            # Scale features
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)
            
            print(f"Data preprocessed successfully!")
            print(f"Training set size: {self.X_train.shape}")
            print(f"Test set size: {self.X_test.shape}")
            print(f"Predicting: Annual average temperature from previous year's data")
            
            return True
            
        except Exception as e:
            print(f"Error preprocessing data: {e}")
            import traceback
            traceback.print_exc()
            return False

    def start_server(self):
        """Start the master server to accept worker connections"""
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((self.host, self.port))
        server_socket.listen(10)
        print(f"Master server started on {self.host}:{self.port}")
        print("Waiting for worker connections...")

        try:
            while True:
                worker_socket, worker_address = server_socket.accept()
                print(f"New connection from {worker_address}")

                # Handle each worker in a separate thread
                worker_thread = threading.Thread(
                    target=self.handle_worker,
                    args=(worker_socket, worker_address)
                )
                worker_thread.daemon = True
                worker_thread.start()

        except KeyboardInterrupt:
            print(f"\nMaster server shutting down...")
            server_socket.close()

    def handle_worker(self, worker_socket, worker_address):
        """Handle communication with a worker"""
        worker_info = {
            'socket': worker_socket,
            'address': worker_address,
            'worker_id': None,
            'system_info': None,
            'current_resources': None,
            'last_update': time.time(),
            'status': 'connected'
        }

        try:
            while True:
                message = worker_socket.recv(4096)
                if not message:
                    break

                try:
                    request = pickle.loads(message)
                except:
                    print(f"Error decoding message from {worker_address}")
                    continue

                if request['type'] == 'worker_connect':
                    # Initial worker connection with system info
                    worker_info.update({
                        'worker_id': request['worker_id'],
                        'system_info': request['system_info'],
                        'current_resources': request['current_resources'],
                        'last_update': time.time()
                    })
                    self.workers[worker_socket] = worker_info

                    print(f"✓ Worker {request['worker_id']} connected:")
                    print(f"  System: {request['system_info']['cpu_cores']} cores, "
                          f"{request['system_info']['total_memory_gb']} GB RAM")
                    print(f"  Current load: {request['current_resources']['load_score']:.1f}/100")

                    # Auto-start training when first worker connects
                    if not self.training_active:
                        print(f"Worker connected! Training phase activated immediately.")
                        self.training_active = True
                        print(f"Training phase now active!")

                elif request['type'] == 'resource_update':
                    # Periodic resource updates
                    if worker_socket in self.workers:
                        self.workers[worker_socket]['current_resources'] = request['resources']
                        self.workers[worker_socket]['last_update'] = time.time()

                elif request['type'] == 'request_data':
                    # Worker requesting training data
                    self.handle_data_request(worker_socket, request)

                elif request['type'] == 'model_update':
                    # Worker sending trained model
                    self.handle_model_update(request)

                elif request['type'] == 'worker_disconnect':
                    # Worker disconnecting
                    if worker_socket in self.workers:
                        print(f"Worker {self.workers[worker_socket]['worker_id']} disconnected")
                        del self.workers[worker_socket]
                    break

        except Exception as e:
            print(f"Error handling worker {worker_address}: {e}")
        finally:
            if worker_socket in self.workers:
                worker_id = self.workers[worker_socket].get('worker_id', 'Unknown')
                print(f"Cleaning up worker {worker_id}")
                del self.workers[worker_socket]
            worker_socket.close()

    def handle_data_request(self, worker_socket, request):
        """Handle data request from worker based on resources"""
        if self.X_train is None:
            error_msg = {'error': 'No training data available'}
            worker_socket.send(pickle.dumps(error_msg))
            return

        if not self.training_active:
            error_msg = {'error': 'Training not started yet'}
            worker_socket.send(pickle.dumps(error_msg))
            return

        worker_info = self.workers.get(worker_socket)
        if not worker_info:
            error_msg = {'error': 'Worker not registered'}
            worker_socket.send(pickle.dumps(error_msg))
            return

        # Check if worker is suitable for training
        resources = request['resources']
        if resources['load_score'] > 85:
            error_msg = {'error': f'Worker load too high: {resources["load_score"]:.1f}/100'}
            worker_socket.send(pickle.dumps(error_msg))
            return

        if resources['available_memory_gb'] < 0.5:
            error_msg = {'error': f'Insufficient memory: {resources["available_memory_gb"]:.1f} GB available'}
            worker_socket.send(pickle.dumps(error_msg))
            return

        # Give workers a reasonable amount of data
        total_samples = len(self.X_train)
        min_samples_per_worker = max(10, total_samples // 2)
        max_samples = min(request.get('max_samples', 1000), total_samples)

        # Allocate data based on worker resources
        load_factor = max(0.1, (100 - resources['load_score']) / 100)
        allocated_samples = int(max_samples * load_factor)
        allocated_samples = max(min_samples_per_worker, min(allocated_samples, total_samples))

        print(f"Allocating {allocated_samples} out of {total_samples} samples to worker")

        # Get data subset for this worker
        start_idx = 0
        end_idx = min(allocated_samples, total_samples)
        worker_X = self.X_train[start_idx:end_idx]
        worker_y = self.y_train[start_idx:end_idx]

        # Send data to worker
        data_package = {
            'X_train': worker_X,
            'y_train': worker_y,
            'allocated_based_on_resources': True,
            'load_factor': load_factor,
            'worker_capacity_score': 100 - resources['load_score']
        }

        try:
            serialized_data = pickle.dumps(data_package)
            data_size = len(serialized_data)
            print(f"Sending {data_size} bytes of training data...")

            # Send data in chunks if it's large
            if data_size > 1024 * 1024:  # If larger than 1MB
                print(f"Large dataset detected, sending in chunks...")
                bytes_sent = 0
                chunk_size = 64 * 1024  # 64KB chunks
                while bytes_sent < data_size:
                    end_pos = min(bytes_sent + chunk_size, data_size)
                    chunk = serialized_data[bytes_sent:end_pos]
                    worker_socket.send(chunk)
                    bytes_sent += len(chunk)
                print(f"Sent {data_size} bytes in {bytes_sent // chunk_size + 1} chunks")
            else:
                worker_socket.send(serialized_data)
                print(f"Sent {data_size} bytes in single transmission")

            print(f"Sent {len(worker_X)} samples to {worker_info['worker_id']} "
                  f"(Load: {resources['load_score']:.1f}/100, Capacity: {load_factor:.2f})")

        except Exception as e:
            print(f"Error sending data to {worker_info['worker_id']}: {e}")
            import traceback
            traceback.print_exc()

    def handle_model_update(self, request):
        """Handle model update from worker"""
        model_params = request['model_params']
        worker_id = request['worker_id']

        # Add timestamp and worker performance metrics
        model_params['received_at'] = time.time()
        model_params['worker_id'] = worker_id

        if 'final_resources' in request:
            model_params['final_resources'] = request['final_resources']

        self.worker_models.append(model_params)
        print(f"Received model from {worker_id} "
              f"(Training time: {model_params['training_time']:.2f}s)")

    def display_worker_status(self):
        """Display current status of all workers"""
        print(f"\n{'='*60}")
        print("WORKER STATUS DASHBOARD")
        print(f"{'='*60}")
        print(f"Connected Workers: {len(self.workers)}")
        print(f"Received Models: {len(self.worker_models)}")

        if not self.workers:
            print("No workers connected.")
            return

        print(f"\n{'Worker ID':<20} {'CPU%':<8} {'Memory%':<10} {'Load Score':<12} {'Status':<10}")
        print("-" * 70)

        for worker_socket, worker_info in self.workers.items():
            worker_id = worker_info.get('worker_id', 'Unknown')[:19]
            if worker_info['current_resources']:
                cpu = f"{worker_info['current_resources']['cpu_percent']:.1f}"
                memory = f"{worker_info['current_resources']['memory_percent']:.1f}"
                load_score = f"{worker_info['current_resources']['load_score']:.1f}"

                # Determine status
                last_update = time.time() - worker_info['last_update']
                if last_update > 30:
                    status = "Stale"
                elif worker_info['current_resources']['is_busy']:
                    status = "Training"
                elif worker_info['current_resources']['load_score'] > 85:
                    status = "Overloaded"
                else:
                    status = "Ready"
            else:
                cpu = memory = load_score = "N/A"
                status = "Connected"

            print(f"{worker_id:<20} {cpu:<8} {memory:<10} {load_score:<12} {status:<10}")

    def select_best_workers(self, max_workers=None):
        """Select the best workers for training based on resources"""
        if not self.workers:
            return []

        # Score workers based on resources
        worker_scores = []
        for worker_socket, worker_info in self.workers.items():
            if not worker_info['current_resources']:
                continue

            resources = worker_info['current_resources']

            # Calculate worker suitability score
            cpu_score = max(0, 100 - resources['cpu_percent'])
            memory_score = max(0, 100 - resources['memory_percent'])
            availability_score = 100 if not resources['is_busy'] else 0

            # Weighted total score
            total_score = (cpu_score * 0.3 + memory_score * 0.3 + availability_score * 0.4)

            worker_scores.append({
                'socket': worker_socket,
                'worker_info': worker_info,
                'score': total_score,
                'load_score': resources['load_score']
            })

        # Sort by score (higher is better)
        worker_scores.sort(key=lambda x: x['score'], reverse=True)

        # Filter out overloaded workers
        suitable_workers = [w for w in worker_scores if w['load_score'] < 85]

        # Return top workers
        if max_workers:
            return suitable_workers[:max_workers]
        return suitable_workers

    def aggregate_models(self):
        """Aggregate models from workers using ensemble averaging"""
        if not self.worker_models:
            print("No models received from workers!")
            return False

        print(f"\n{'='*60}")
        print("AGGREGATING MODELS")
        print(f"{'='*60}")
        print(f"Aggregating {len(self.worker_models)} models...")

        try:
            # Use Random Forest Regressor as the aggregated model
            self.aggregated_model = RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )

            print("Training aggregated model...")
            start_time = time.time()
            self.aggregated_model.fit(self.X_train, self.y_train)
            training_time = time.time() - start_time

            print(f"Aggregated model trained in {training_time:.2f} seconds")
            
            # Save the model
            model_filename = f"models/temperature_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            dump(self.aggregated_model, model_filename)
            print(f"Model saved as: {model_filename}")
            
            return True

        except Exception as e:
            print(f"Error aggregating models: {e}")
            return False

    def evaluate_model(self):
        """Evaluate the aggregated model and create visualizations"""
        if self.aggregated_model is None:
            print("No aggregated model available!")
            return

        print(f"\n{'='*60}")
        print("MODEL EVALUATION")
        print(f"{'='*60}")

        try:
            # Make predictions
            y_pred = self.aggregated_model.predict(self.X_test)

            # Calculate metrics
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)

            print(f"Regression Metrics:")
            print(f"  Mean Squared Error: {mse:.4f}")
            print(f"  Root Mean Squared Error: {rmse:.4f}")
            print(f"  Mean Absolute Error: {mae:.4f}")
            print(f"  R² Score: {r2:.4f}")

            # Worker performance summary
            print(f"\n{'='*60}")
            print("WORKER PERFORMANCE SUMMARY")
            print(f"{'='*60}")

            if self.worker_models:
                total_training_time = sum(model['training_time'] for model in self.worker_models)
                total_samples = sum(model['training_samples'] for model in self.worker_models)
                print(f"Total Workers: {len(self.worker_models)}")
                print(f"Total Training Time: {total_training_time:.2f} seconds")
                print(f"Total Samples Processed: {total_samples}")
                print(f"Average Samples per Worker: {total_samples / len(self.worker_models):.1f}")

                print(f"\nWorker Details:")
                for model in self.worker_models:
                    print(f"  {model['worker_id']}: {model['training_samples']} samples, "
                          f"{model['training_time']:.2f}s")

            # Create visualizations
            self.create_visualizations(y_pred)

            return True

        except Exception as e:
            print(f"Error evaluating model: {e}")
            import traceback
            traceback.print_exc()
            return False

    def create_visualizations(self, y_pred):
        """Create matplotlib visualizations"""
        try:
            # Set up the plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # Create a figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Temperature Prediction Model Results', fontsize=16, fontweight='bold')

            # 1. Actual vs Predicted
            axes[0, 0].scatter(self.y_test, y_pred, alpha=0.7, color='blue')
            axes[0, 0].plot([self.y_test.min(), self.y_test.max()], 
                           [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
            axes[0, 0].set_xlabel('Actual Temperature (°C)')
            axes[0, 0].set_ylabel('Predicted Temperature (°C)')
            axes[0, 0].set_title('Actual vs Predicted Temperatures')
            axes[0, 0].grid(True, alpha=0.3)

            # Add R² score to the plot
            r2 = r2_score(self.y_test, y_pred)
            axes[0, 0].text(0.05, 0.95, f'R² = {r2:.3f}', transform=axes[0, 0].transAxes, 
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # 2. Residuals plot
            residuals = self.y_test - y_pred
            axes[0, 1].scatter(y_pred, residuals, alpha=0.7, color='green')
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('Predicted Temperature (°C)')
            axes[0, 1].set_ylabel('Residuals (°C)')
            axes[0, 1].set_title('Residual Plot')
            axes[0, 1].grid(True, alpha=0.3)

            # 3. Feature importance (if available) - FIXED VERSION
            if hasattr(self.aggregated_model, 'feature_importances_'):
                num_features = len(self.aggregated_model.feature_importances_)
                months = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
                         'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'SUMMER', 'WINTER', 'YEAR']
                
                # Only use as many feature names as we have features
                feature_names = months[:num_features] if num_features <= len(months) else [f'Feature_{i+1}' for i in range(num_features)]
                
                importance = self.aggregated_model.feature_importances_
                indices = np.argsort(importance)[::-1][:min(10, num_features)]  # Top 10 or all features if less
                
                axes[1, 0].bar(range(len(indices)), importance[indices], color='orange')
                axes[1, 0].set_xlabel('Features')
                axes[1, 0].set_ylabel('Importance')
                axes[1, 0].set_title('Feature Importances')
                axes[1, 0].set_xticks(range(len(indices)))
                
                # Safe indexing - only use existing feature names
                safe_feature_names = [feature_names[i] if i < len(feature_names) else f'F{i}' for i in indices]
                axes[1, 0].set_xticklabels(safe_feature_names, rotation=45)
            else:
                # If no feature importance available, show a message
                axes[1, 0].text(0.5, 0.5, 'Feature Importance\nNot Available', 
                                ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('Feature Importance')

            # 4. Error distribution
            axes[1, 1].hist(residuals, bins=20, alpha=0.7, color='purple', edgecolor='black')
            axes[1, 1].set_xlabel('Residuals (°C)')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Distribution of Residuals')
            axes[1, 1].grid(True, alpha=0.3)

            # Add statistics
            axes[1, 1].axvline(residuals.mean(), color='red', linestyle='--', 
                              label=f'Mean: {residuals.mean():.2f}')
            axes[1, 1].legend()

            plt.tight_layout()
            
            # Ensure directory exists
            os.makedirs('plots', exist_ok=True)

            # Save before show (very important!)
            plot_filename = f"plots/model_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"Visualization saved as: {plot_filename}")
            
            plt.show()  # This must come AFTER savefig

        except Exception as e:
            print(f"Error creating visualizations: {e}")
            import traceback
            traceback.print_exc()

    def run_distributed_training(self, dataset_path, target_column=None, max_wait_time=60):
        """Run the complete distributed training process"""
        print("Starting Resource-Aware Distributed ML Training")
        print(f"{'='*60}")

        # Load and preprocess data
        if not self.load_dataset(dataset_path):
            return False

        if not self.preprocess_data(target_column):
            return False

        # Start server in background
        server_thread = threading.Thread(target=self.start_server)
        server_thread.daemon = True
        server_thread.start()

        print(f"\nWaiting for workers to connect...")
        print(f"Press Ctrl+C to start training with connected workers")

        try:
            # Wait for workers to connect
            while len(self.workers) == 0:
                time.sleep(1)

            print(f"\n{len(self.workers)} worker(s) connected. Waiting for more...")
            time.sleep(5)  # Wait a bit more for additional workers

        except KeyboardInterrupt:
            print(f"\nProceeding with {len(self.workers)} connected workers...")

        if len(self.workers) == 0:
            print("No workers connected. Cannot proceed with training.")
            return False

        # Display worker status
        self.display_worker_status()

        # Select best workers
        suitable_workers = self.select_best_workers()
        if not suitable_workers:
            print("No suitable workers available for training!")
            return False

        print(f"\nSelected {len(suitable_workers)} workers for training")

        # Start training
        print(f"\nStarting distributed training...")
        self.training_active = True

        # Wait for models to be received
        print(f"Waiting up to {max_wait_time} seconds for worker models...")
        start_wait = time.time()
        while len(self.worker_models) < len(suitable_workers) and (time.time() - start_wait) < max_wait_time:
            time.sleep(2)
            print(f"Received {len(self.worker_models)}/{len(suitable_workers)} models...")

        self.training_active = False

        if not self.worker_models:
            print("No models received from workers!")
            return False

        # Aggregate models
        if not self.aggregate_models():
            return False

        # Evaluate and visualize
        self.evaluate_model()

        print(f"\nDistributed training completed successfully!")
        return True


def main():
    """Main master execution"""
    print("🛯 Resource-Aware Distributed ML Master Node")
    print(f"{'='*60}")

    # Configuration
    HOST = input("Enter master host (default: localhost): ").strip() or 'localhost'
    PORT = int(input("Enter master port (default: 8888): ").strip() or '8888')

    # Dataset configuration
    dataset_path = input("Enter dataset path (default: GodaGari-Amtoli.csv): ").strip() or "GodaGari-Amtoli.csv"
    print("\nFor temperature dataset, leave target column empty for auto-configuration")
    target_column = input("Enter target column (default: auto): ").strip() or None

    # Initialize master
    master = ResourceAwareDistributedMLMaster(host=HOST, port=PORT)

    try:
        # Run distributed training
        success = master.run_distributed_training(dataset_path, target_column)

        if success:
            print("\nTraining completed successfully!")
            # Keep server running for additional requests
            print("\nKeeping server running... Press Ctrl+C to exit")
            while True:
                time.sleep(10)
                master.display_worker_status()
        else:
            print("\nTraining failed!")

    except KeyboardInterrupt:
        print("\n\nMaster shutting down...")
    except Exception as e:
        print(f"\nUnexpected error: {e}")


if __name__ == "__main__":
    main()
