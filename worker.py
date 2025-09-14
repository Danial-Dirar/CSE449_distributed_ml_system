import socket
import pickle
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import psutil # For system resource monitoring
import platform
import threading

class EnhancedDistributedMLWorker:
    def __init__(self, master_host='localhost', master_port=8888, worker_id=None):
        self.master_host = master_host
        self.master_port = master_port
        self.worker_id = worker_id or f"worker_{platform.node()}_{int(time.time())}"
        self.socket = None
        self.model = None
        self.is_busy = False
        self.system_info = self.get_system_info()

    def get_system_info(self):
        """Get system specifications and current resource usage"""
        return {
            'hostname': platform.node(),
            'cpu_cores': psutil.cpu_count(logical=False),
            'cpu_threads': psutil.cpu_count(logical=True),
            'total_memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
            'platform': platform.system(),
            'python_version': platform.python_version()
        }

    def get_current_resources(self):
        """Get current resource usage"""
        # Get CPU usage over 1 second interval
        cpu_percent = psutil.cpu_percent(interval=1)

        # Get memory info
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        available_memory_gb = round(memory.available / (1024**3), 2)

        # Get disk usage of current directory
        disk = psutil.disk_usage('.')
        disk_percent = (disk.used / disk.total) * 100

        # Get network I/O stats
        net_io = psutil.net_io_counters()

        return {
            'timestamp': time.time(),
            'cpu_percent': cpu_percent,
            'memory_percent': memory_percent,
            'available_memory_gb': available_memory_gb,
            'disk_percent': round(disk_percent, 1),
            'network_bytes_sent': net_io.bytes_sent,
            'network_bytes_recv': net_io.bytes_recv,
            'is_busy': self.is_busy,
            'load_score': self.calculate_load_score(cpu_percent, memory_percent)
        }

    def calculate_load_score(self, cpu_percent, memory_percent):
        """Calculate a load score (0-100, lower is better)"""
        # Weighted combination of CPU and memory usage
        load_score = (cpu_percent * 0.6) + (memory_percent * 0.4)
        
        # Add penalty if worker is already busy
        if self.is_busy:
            load_score += 50
        
        return min(load_score, 100)  # Cap at 100

    def is_suitable_for_task(self, min_memory_gb=1, max_cpu_percent=80):
        """Check if this worker is suitable for taking on a task"""
        resources = self.get_current_resources()
        
        suitable = (
            resources['available_memory_gb'] >= min_memory_gb and
            resources['cpu_percent'] <= max_cpu_percent and
            not self.is_busy
        )
        
        return suitable, resources

    def connect_to_master(self):
        """Connect to the master node with resource information"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.master_host, self.master_port))

            # Send initial handshake with system info
            handshake = {
                'type': 'worker_connect',
                'worker_id': self.worker_id,
                'system_info': self.system_info,
                'current_resources': self.get_current_resources()
            }

            self.socket.send(pickle.dumps(handshake))
            print(f"Worker {self.worker_id} connected to master at {self.master_host}:{self.master_port}")
            print(f"System: {self.system_info['cpu_cores']} cores, {self.system_info['total_memory_gb']} GB RAM")

            return True

        except Exception as e:
            print(f"Error connecting to master: {e}")
            return False

    def send_resource_update(self):
        """Send periodic resource updates to master"""
        try:
            update = {
                'type': 'resource_update',
                'worker_id': self.worker_id,
                'resources': self.get_current_resources()
            }

            self.socket.send(pickle.dumps(update))
            return True

        except Exception as e:
            print(f"Error sending resource update: {e}")
            return False

    def request_training_data(self):
        """Request training data from master if resources are available"""
        # Check if we're suitable for training
        suitable, resources = self.is_suitable_for_task()

        if not suitable:
            print(f"Worker {self.worker_id} not suitable for training:")
            print(f"  CPU: {resources['cpu_percent']:.1f}%, Memory: {resources['memory_percent']:.1f}%")
            print(f"  Available Memory: {resources['available_memory_gb']:.1f} GB")
            return None

        try:
            request = {
                'type': 'request_data',
                'worker_id': self.worker_id,
                'resources': resources,
                'max_samples': self.estimate_max_samples(resources)
            }

            print(f"Requesting training data (Load Score: {resources['load_score']:.1f}/100)...")

            # Send request
            self.socket.send(pickle.dumps(request))

            # Receive data with proper buffering for large datasets
            print("Receiving training data...")
            data_chunks = []
            total_received = 0

            # First, try to get the data size (if master sends it)
            try:
                while True:
                    chunk = self.socket.recv(8192)  # Smaller chunks for reliability
                    if not chunk:
                        break

                    data_chunks.append(chunk)
                    total_received += len(chunk)

                    # Try to deserialize what we have so far
                    try:
                        combined_data = b''.join(data_chunks)
                        training_package = pickle.loads(combined_data)
                        # If we successfully loaded it, we're done
                        print(f"Successfully received {total_received} bytes of training data")
                        break
                    except (pickle.UnpicklingError, EOFError):
                        # Need more data, continue receiving
                        continue

                    # Safety check - don't receive more than 100MB
                    if total_received > 100 * 1024 * 1024:
                        print("Error: Data too large (>100MB)")
                        return None

            except Exception as e:
                print(f"Error receiving data: {e}")
                return None

            # Check if we received HTTP response instead of pickle data
            combined_data = b''.join(data_chunks)
            if combined_data.startswith(b'HTTP/') or combined_data.startswith(b'<'):
                print("Received HTTP/HTML response instead of training data")
                return None

            # Check for error messages
            if 'error' in training_package:
                print(f"Master error: {training_package['error']}")
                return None

            print(f"Received training data: {len(training_package['X_train'])} samples")
            return training_package

        except Exception as e:
            print(f"Error requesting training data: {e}")
            return None

    def estimate_max_samples(self, resources):
        """Estimate maximum samples this worker can handle based on resources"""
        # Base samples on available memory (rough estimate)
        base_samples = int(resources['available_memory_gb'] * 100)  # 100 samples per GB

        # Adjust based on CPU load (higher load = fewer samples)
        cpu_factor = max(0.1, (100 - resources['cpu_percent']) / 100)
        estimated_samples = int(base_samples * cpu_factor)

        # Set reasonable bounds
        return max(50, min(estimated_samples, 2000))

    def initialize_model(self, model_type='random_forest'):
        """Initialize the ML model based on type"""
        try:
            if model_type == 'random_forest':
                self.model = RandomForestRegressor(
                    n_estimators=100, 
                    max_depth=10,
                    min_samples_split=5,
                    random_state=42,
                    n_jobs=-1
                )
            elif model_type == 'linear_regression':
                self.model = LinearRegression()
            elif model_type == 'svm':
                self.model = SVR(kernel='rbf', C=1.0, gamma='auto')
            else:
                # Default to Random Forest
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=5, 
                    random_state=42,
                    n_jobs=-1
                )

            print(f"Initialized {model_type} model")
            return True

        except Exception as e:
            print(f"Error initializing model: {e}")
            return False

    def train_model(self, X_train, y_train):
        """Train the model on provided data"""
        if self.model is None:
            print("Model not initialized!")
            return False

        try:
            print(f"Training {type(self.model).__name__} model on {len(X_train)} samples...")

            # Mark as busy
            self.is_busy = True

            # Get resources before training
            start_resources = self.get_current_resources()
            print(f"Worker resources at training start:")
            print(f"  CPU: {start_resources['cpu_percent']:.1f}%")
            print(f"  Memory: {start_resources['memory_percent']:.1f}%")
            print(f"  Available Memory: {start_resources['available_memory_gb']:.1f} GB")

            # Train the model
            start_time = time.time()
            self.model.fit(X_train, y_train)
            training_time = time.time() - start_time

            # Get final resources
            final_resources = self.get_current_resources()

            print(f"Model training completed in {training_time:.2f} seconds")
            print(f"Final CPU: {final_resources['cpu_percent']:.1f}%, Memory: {final_resources['memory_percent']:.1f}%")

            # Mark as not busy
            self.is_busy = False

            return {
                'success': True,
                'training_time': training_time,
                'training_samples': len(X_train),
                'initial_resources': start_resources,
                'final_resources': final_resources,
                'model_type': type(self.model).__name__
            }

        except Exception as e:
            print(f"Error training model: {e}")
            self.is_busy = False
            return {'success': False, 'error': str(e)}

    def send_model_update(self, training_result):
        """Send trained model parameters to master"""
        try:
            # For regression models, we'll send the training results and basic model info
            model_update = {
                'type': 'model_update',
                'worker_id': self.worker_id,
                'model_params': {
                    'model_type': training_result['model_type'],
                    'training_time': training_result['training_time'],
                    'training_samples': training_result['training_samples'],
                    'worker_id': self.worker_id,
                    'timestamp': time.time()
                }
            }

            # Add final resources if available
            if 'final_resources' in training_result:
                model_update['final_resources'] = training_result['final_resources']

            self.socket.send(pickle.dumps(model_update))
            print(f"Model update sent to master")
            return True

        except Exception as e:
            print(f"Error sending model update: {e}")
            return False

    def disconnect(self):
        """Disconnect from master"""
        try:
            if self.socket:
                disconnect_msg = {
                    'type': 'worker_disconnect',
                    'worker_id': self.worker_id
                }
                self.socket.send(pickle.dumps(disconnect_msg))
                self.socket.close()
                print(f"Worker {self.worker_id} disconnected from master")
        except:
            pass

    def run_training_cycle(self, model_type='random_forest'):
        """Run complete training cycle"""
        try:
            # 1. Connect to master
            if not self.connect_to_master():
                return False

            # 2. Initialize model
            if not self.initialize_model(model_type):
                return False

            # 3. Request training data
            training_data = self.request_training_data()
            if training_data is None:
                return False

            # 4. Train model
            training_result = self.train_model(
                training_data['X_train'], 
                training_data['y_train']
            )

            if not training_result['success']:
                print(f"Training failed: {training_result.get('error', 'Unknown error')}")
                return False

            # 5. Send model update to master
            if not self.send_model_update(training_result):
                return False

            print(f"Training cycle completed successfully!")
            return True

        except Exception as e:
            print(f"Error in training cycle: {e}")
            return False


def main():
    """Main worker execution"""
    print("=== Enhanced Distributed ML Worker Node ===")

    # System resource check
    print("System Check:")
    try:
        cpu_cores = psutil.cpu_count(logical=False)
        cpu_threads = psutil.cpu_count(logical=True)
        memory = psutil.virtual_memory()
        print(f"  CPU Cores: {cpu_cores} physical, {cpu_threads} logical")
        print(f"  Total Memory: {round(memory.total / (1024**3), 2)} GB")
        print(f"  Available Memory: {round(memory.available / (1024**3), 2)} GB")
        print(f"  Current CPU Usage: {psutil.cpu_percent(interval=1):.1f}%")
    except Exception as e:
        print(f"  Error getting system info: {e}")

    # Check CPU usage
    current_cpu = psutil.cpu_percent(interval=1)
    if current_cpu > 90:
        print("Warning: High CPU usage. Consider closing other applications.")

    # Configuration
    MASTER_HOST = input("Enter master host (default: localhost): ").strip() or 'localhost'
    MASTER_PORT = int(input("Enter master port (default: 8888): ").strip() or '8888')
    WORKER_ID = input("Enter worker ID (default: auto): ").strip() or None

    # Model type selection
    print("\nAvailable model types:")
    print("1. Random Forest (default, CPU-efficient)")
    print("2. Linear Regression (memory-efficient)")
    print("3. Support Vector Machine (slower, accurate)")

    model_choice = input("Select model type (1-3, default: 1): ").strip() or '1'

    model_types = {
        '1': 'random_forest',
        '2': 'linear_regression',
        '3': 'svm'
    }

    model_type = model_types.get(model_choice, 'random_forest')

    # Initialize enhanced worker
    worker = EnhancedDistributedMLWorker(
        master_host=MASTER_HOST,
        master_port=MASTER_PORT,
        worker_id=WORKER_ID
    )

    print(f"\n=== Enhanced Worker {worker.worker_id} Starting ===")
    print(f"System specs: {worker.system_info}")

    try:
        # Run training cycle
        success = worker.run_training_cycle(model_type)

        if success:
            print("\nTraining completed successfully!")
            print("Worker will now wait for master to aggregate models...")

            # Keep connection alive and monitor resources
            for i in range(30):  # Wait 30 seconds
                resources = worker.get_current_resources()
                print(f"Monitoring... CPU: {resources['cpu_percent']:.1f}%, Memory: {resources['memory_percent']:.1f}%")
                time.sleep(1)
        else:
            print("\nTraining failed!")

    except KeyboardInterrupt:
        print("\nWorker interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
    finally:
        worker.disconnect()


if __name__ == "__main__":
    # Check if psutil is installed
    try:
        import psutil
    except ImportError:
        print("Error: psutil not installed!")
        print("Install it with: pip install psutil")
        exit(1)

    main()
