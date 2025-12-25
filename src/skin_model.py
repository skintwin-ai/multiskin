from flask import Blueprint, jsonify, request
from flask_cors import cross_origin
import json
import time
import traceback
import logging

# Import the multiscale skin model components
try:
    from src.main_integration import create_multiscale_skin_system, MultiscaleSkinOpenCogSystem
    from src.tensor_field import TensorFieldModel, ScaleLevel
    from src.gradient_dynamics import GradientDynamicsSystem
    from src.cognitive_agents import AgentType
except ImportError as e:
    logging.error(f"Failed to import skin model components: {e}")
    # Create mock classes for development
    class MultiscaleSkinOpenCogSystem:
        def __init__(self):
            self.system_id = "mock-system"
            self.is_running = False
        
        def start_system(self):
            self.is_running = True
            return {"status": "started", "system_id": self.system_id}
        
        def stop_system(self):
            self.is_running = False
            return {"status": "stopped"}
        
        def simulate_step(self, dt=0.01):
            return {
                "simulation_time": time.time(),
                "patterns_detected": 5,
                "emergent_phenomena": ["barrier_formation", "gradient_coupling"],
                "agent_insights": {
                    "deep_tree_echo": "Novel pattern detected in lipid organization",
                    "marduk": "Tensor field stability confirmed",
                    "ceo": "System coordination optimal"
                }
            }
        
        def get_system_status(self):
            return {
                "system_id": self.system_id,
                "is_running": self.is_running,
                "components": {
                    "tensor_field": "operational",
                    "gradient_system": "operational",
                    "cognitive_agents": "operational",
                    "atomspace": "operational"
                }
            }
    
    def create_multiscale_skin_system():
        return MultiscaleSkinOpenCogSystem()

skin_model_bp = Blueprint('skin_model', __name__)

# Global system instance
system_instance = None

@skin_model_bp.route('/system/create', methods=['POST'])
@cross_origin()
def create_system():
    """Create a new multiscale skin system instance"""
    global system_instance
    try:
        system_instance = create_multiscale_skin_system()
        return jsonify({
            "success": True,
            "message": "System created successfully",
            "system_id": getattr(system_instance, 'system_id', 'unknown')
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/system/start', methods=['POST'])
@cross_origin()
def start_system():
    """Start the multiscale skin system"""
    global system_instance
    if system_instance is None:
        return jsonify({
            "success": False,
            "error": "System not created. Call /api/system/create first."
        }), 400
    
    try:
        result = system_instance.start_system()
        return jsonify({
            "success": True,
            "message": "System started successfully",
            "result": result
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/system/stop', methods=['POST'])
@cross_origin()
def stop_system():
    """Stop the multiscale skin system"""
    global system_instance
    if system_instance is None:
        return jsonify({
            "success": False,
            "error": "System not created."
        }), 400
    
    try:
        result = system_instance.stop_system()
        return jsonify({
            "success": True,
            "message": "System stopped successfully",
            "result": result
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/system/status', methods=['GET'])
@cross_origin()
def get_system_status():
    """Get the current system status"""
    global system_instance
    if system_instance is None:
        return jsonify({
            "success": False,
            "error": "System not created.",
            "status": "not_created"
        })
    
    try:
        status = system_instance.get_system_status()
        return jsonify({
            "success": True,
            "status": status
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/simulation/step', methods=['POST'])
@cross_origin()
def simulate_step():
    """Run a single simulation step"""
    global system_instance
    if system_instance is None:
        return jsonify({
            "success": False,
            "error": "System not created."
        }), 400
    
    try:
        data = request.get_json() or {}
        dt = data.get('dt', 0.01)
        
        result = system_instance.simulate_step(dt=dt)
        return jsonify({
            "success": True,
            "result": result
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/simulation/run', methods=['POST'])
@cross_origin()
def run_simulation():
    """Run a time series simulation"""
    global system_instance
    if system_instance is None:
        return jsonify({
            "success": False,
            "error": "System not created."
        }), 400
    
    try:
        data = request.get_json() or {}
        duration = data.get('duration', 0.1)
        dt = data.get('dt', 0.01)
        
        # Run multiple simulation steps
        results = []
        current_time = 0
        while current_time < duration:
            step_result = system_instance.simulate_step(dt=dt)
            step_result['time'] = current_time
            results.append(step_result)
            current_time += dt
        
        return jsonify({
            "success": True,
            "results": results,
            "total_steps": len(results),
            "duration": duration
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/agents/status', methods=['GET'])
@cross_origin()
def get_agents_status():
    """Get the status of all cognitive agents"""
    try:
        # Mock agent status for now
        agents_status = {
            "deep_tree_echo": {
                "status": "active",
                "role": "Novelty Detection & Exploration",
                "current_task": "Analyzing lipid gradient patterns",
                "insights_generated": 12,
                "last_activity": time.time()
            },
            "marduk": {
                "status": "active",
                "role": "Structured Analysis & Logic",
                "current_task": "Tensor field stability analysis",
                "analyses_completed": 8,
                "last_activity": time.time()
            },
            "ceo": {
                "status": "active",
                "role": "Coordination & Neural Computation",
                "current_task": "Agent coordination and resource allocation",
                "coordination_events": 25,
                "last_activity": time.time()
            }
        }
        
        return jsonify({
            "success": True,
            "agents": agents_status
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/gradients/status', methods=['GET'])
@cross_origin()
def get_gradients_status():
    """Get the current gradient field status"""
    try:
        # Mock gradient status
        gradients_status = {
            "ph_gradient": {
                "surface_ph": 5.5,
                "deep_ph": 7.4,
                "gradient_strength": 0.8,
                "stability": "stable"
            },
            "water_activity": {
                "surface_aw": 0.3,
                "deep_aw": 0.99,
                "gradient_strength": 0.9,
                "stability": "stable"
            },
            "lipid_concentration": {
                "surface_concentration": 0.7,
                "deep_concentration": 0.2,
                "gradient_strength": 0.75,
                "stability": "fluctuating"
            }
        }
        
        return jsonify({
            "success": True,
            "gradients": gradients_status
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/patterns/emergent', methods=['GET'])
@cross_origin()
def get_emergent_patterns():
    """Get detected emergent patterns"""
    try:
        # Mock emergent patterns
        patterns = [
            {
                "id": "barrier_formation_001",
                "type": "barrier_formation",
                "description": "Spontaneous lipid bilayer organization",
                "confidence": 0.92,
                "scale": "molecular",
                "detected_at": time.time() - 300
            },
            {
                "id": "gradient_coupling_002",
                "type": "gradient_coupling",
                "description": "pH-water activity gradient synchronization",
                "confidence": 0.87,
                "scale": "tissue",
                "detected_at": time.time() - 150
            },
            {
                "id": "cellular_differentiation_003",
                "type": "cellular_differentiation",
                "description": "Keratinocyte maturation cascade",
                "confidence": 0.94,
                "scale": "cellular",
                "detected_at": time.time() - 75
            }
        ]
        
        return jsonify({
            "success": True,
            "patterns": patterns,
            "total_patterns": len(patterns)
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@skin_model_bp.route('/health', methods=['GET'])
@cross_origin()
def health_check():
    """Health check endpoint"""
    return jsonify({
        "success": True,
        "message": "Multiscale Skin Model API is running",
        "timestamp": time.time(),
        "version": "1.0.0"
    })

