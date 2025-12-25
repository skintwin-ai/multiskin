"""
Multiscale Skin Model - Main Integration Module
==============================================

This module provides the main integration point for the multiscale skin model
with OpenCog Unified Base, bringing together all components into a unified system.

Author: Manus AI
Date: July 17, 2025
"""

import numpy as np
import jax.numpy as jnp
from typing import Dict, List, Tuple, Optional, Any
import uuid
import json
from datetime import datetime
import logging

# Import all skin model components
from tensor_field import SkinTensorFieldModel, TensorField, ScaleLevel
from scale_mappings import MultiscaleMapper, create_example_molecular_states
from gradient_dynamics import CoupledGradientSystem, create_example_gradient_system
from cross_scale_coupling import MultiscaleCouplingNetwork, create_example_coupling_network
from atomspace_bridge import SkinModelAtomspace, create_integrated_skin_atomspace
from cognitive_agents import CognitiveAgentNetwork, create_cognitive_agent_network

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiscaleSkinOpenCogSystem:
    """
    Complete multiscale skin model integrated with OpenCog Unified Base
    
    This is the main system class that orchestrates all components and provides
    a unified interface for multiscale skin modeling with cognitive reasoning.
    """
    
    def __init__(self, system_id: str = None):
        self.system_id = system_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        
        # Core components
        self.tensor_field_model: Optional[SkinTensorFieldModel] = None
        self.multiscale_mapper: Optional[MultiscaleMapper] = None
        self.gradient_system: Optional[CoupledGradientSystem] = None
        self.coupling_network: Optional[MultiscaleCouplingNetwork] = None
        self.atomspace: Optional[SkinModelAtomspace] = None
        self.agent_network: Optional[CognitiveAgentNetwork] = None
        
        # System state
        self.initialized = False
        self.running = False
        self.simulation_time = 0.0
        self.time_step = 0.01  # 10ms time steps
        
        # Performance metrics
        self.metrics = {
            'simulation_steps': 0,
            'patterns_detected': 0,
            'emergent_phenomena': 0,
            'agent_insights': 0,
            'system_coherence': 0.0
        }
        
        logger.info(f"MultiscaleSkinOpenCogSystem created with ID: {self.system_id}")
        
    def initialize_system(self, config: Dict[str, Any] = None):
        """Initialize the complete system with all components"""
        logger.info("Initializing MultiscaleSkinOpenCogSystem...")
        
        config = config or {}
        
        try:
            # Initialize tensor field model
            logger.info("Initializing tensor field model...")
            self.tensor_field_model = SkinTensorFieldModel()
            self.tensor_field_model.initialize_standard_skin_model()
            
            # Initialize multiscale mapper
            logger.info("Initializing multiscale mapper...")
            self.multiscale_mapper = MultiscaleMapper()
            
            # Initialize gradient system
            logger.info("Initializing gradient system...")
            self.gradient_system = create_example_gradient_system()
            
            # Initialize coupling network
            logger.info("Initializing coupling network...")
            self.coupling_network = create_example_coupling_network()
            
            # Initialize atomspace with all components
            logger.info("Initializing atomspace...")
            self.atomspace = create_integrated_skin_atomspace()
            
            # Initialize cognitive agent network
            logger.info("Initializing cognitive agent network...")
            self.agent_network = create_cognitive_agent_network(self.atomspace)
            
            self.initialized = True
            logger.info("System initialization complete!")
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            raise
            
    def start_system(self):
        """Start the system simulation"""
        if not self.initialized:
            raise RuntimeError("System must be initialized before starting")
            
        logger.info("Starting MultiscaleSkinOpenCogSystem...")
        
        # Start cognitive agent network
        self.agent_network.start_network()
        
        self.running = True
        logger.info("System started successfully!")
        
    def stop_system(self):
        """Stop the system simulation"""
        logger.info("Stopping MultiscaleSkinOpenCogSystem...")
        
        if self.agent_network:
            self.agent_network.stop_network()
            
        self.running = False
        logger.info("System stopped successfully!")
        
    def simulate_step(self, dt: float = None) -> Dict[str, Any]:
        """Simulate one time step of the system"""
        if not self.running:
            raise RuntimeError("System must be started before simulation")
            
        dt = dt or self.time_step
        
        # Update simulation time
        self.simulation_time += dt
        self.metrics['simulation_steps'] += 1
        
        # Evolve gradient system
        gradient_evolution = self.gradient_system.evolve_coupled_system(dt)
        
        # Apply cross-scale coupling
        coupling_evolution = self.coupling_network.apply_all_couplings()
        
        # Update tensor field based on evolved gradients and couplings
        self._update_tensor_field(gradient_evolution, coupling_evolution)
        
        # Detect patterns and emergent phenomena
        patterns = self.atomspace.detect_emergent_patterns()
        self.metrics['patterns_detected'] += len(patterns)
        
        # Observe emergent phenomena
        if patterns:
            phenomenon_id = self.atomspace.observe_emergent_phenomena(
                "simulation_step_emergence",
                f"Patterns detected at simulation time {self.simulation_time:.3f}",
                {
                    'simulation_time': self.simulation_time,
                    'patterns_count': len(patterns),
                    'gradient_evolution': {k.value: v.tolist() for k, v in gradient_evolution.items()},
                    'coupling_strengths': self.coupling_network.compute_coupling_strengths()
                }
            )
            self.metrics['emergent_phenomena'] += 1
            
        # Update system coherence
        self._update_system_coherence()
        
        # Return step results
        step_results = {
            'simulation_time': self.simulation_time,
            'step_number': self.metrics['simulation_steps'],
            'patterns_detected': len(patterns),
            'gradient_evolution': {k.value: float(jnp.mean(v)) for k, v in gradient_evolution.items()},
            'coupling_strengths': self.coupling_network.compute_coupling_strengths(),
            'system_coherence': self.metrics['system_coherence'],
            'agent_network_status': self.agent_network.get_network_status()
        }
        
        return step_results
        
    def simulate_time_series(self, duration: float, dt: float = None) -> List[Dict[str, Any]]:
        """Simulate system for specified duration"""
        dt = dt or self.time_step
        steps = int(duration / dt)
        
        logger.info(f"Starting time series simulation: {steps} steps over {duration}s")
        
        results = []
        for step in range(steps):
            step_result = self.simulate_step(dt)
            results.append(step_result)
            
            # Log progress every 100 steps
            if (step + 1) % 100 == 0:
                logger.info(f"Completed step {step + 1}/{steps}")
                
        logger.info("Time series simulation complete!")
        return results
        
    def _update_tensor_field(self, gradient_evolution: Dict, coupling_evolution: Dict):
        """Update tensor field based on evolved gradients and couplings"""
        # Simple update mechanism - can be made more sophisticated
        for field_key, field_value in self.tensor_field_model.tensor_field.field_values.items():
            # Apply gradient influence
            gradient_influence = jnp.zeros_like(field_value)
            for gradient_type, gradient_field in gradient_evolution.items():
                if len(gradient_field) >= len(field_value):
                    gradient_influence += 0.01 * gradient_field[:len(field_value)]
                    
            # Apply coupling influence
            coupling_influence = jnp.zeros_like(field_value)
            for scale_level, scale_field in coupling_evolution.items():
                if len(scale_field) >= len(field_value):
                    coupling_influence += 0.005 * scale_field[:len(field_value)]
                    
            # Update field value
            updated_value = field_value + gradient_influence + coupling_influence
            self.tensor_field_model.tensor_field.field_values[field_key] = updated_value
            
    def _update_system_coherence(self):
        """Update system coherence metric"""
        # Calculate coherence based on various system components
        
        # Gradient system coherence
        gradient_coherence = 0.0
        if self.gradient_system.current_gradients:
            gradient_vars = []
            for gradient_field in self.gradient_system.current_gradients.values():
                gradient_vars.append(float(jnp.var(gradient_field)))
            gradient_coherence = 1.0 / (1.0 + np.mean(gradient_vars))
            
        # Coupling network coherence
        coupling_coherence = 0.0
        coupling_stats = self.coupling_network.get_network_statistics()
        if coupling_stats:
            coupling_coherence = 1.0 / (1.0 + coupling_stats.get('change_variance', 1.0))
            
        # Agent network coherence
        agent_coherence = 0.0
        agent_status = self.agent_network.get_network_status()
        if agent_status['network_active']:
            agent_coherence = 0.8  # Assume good coherence when active
            
        # Overall system coherence
        self.metrics['system_coherence'] = (gradient_coherence + coupling_coherence + agent_coherence) / 3.0
        
    def analyze_emergent_behavior(self, time_window: float = 1.0) -> Dict[str, Any]:
        """Analyze emergent behavior over specified time window"""
        
        # Get recent emergent phenomena
        recent_phenomena = self.atomspace.query_emergent_phenomena()
        
        # Filter by time window
        current_time = datetime.now()
        filtered_phenomena = []
        for phenomenon in recent_phenomena:
            phenomenon_time = datetime.fromisoformat(phenomenon['observation_time'])
            time_diff = (current_time - phenomenon_time).total_seconds()
            if time_diff <= time_window:
                filtered_phenomena.append(phenomenon)
                
        # Analyze patterns
        pattern_analysis = self._analyze_pattern_emergence(filtered_phenomena)
        
        # Analyze agent insights
        agent_insights = self._collect_agent_insights()
        
        analysis = {
            'time_window': time_window,
            'phenomena_count': len(filtered_phenomena),
            'pattern_analysis': pattern_analysis,
            'agent_insights': agent_insights,
            'system_metrics': self.metrics.copy(),
            'coherence_trend': self._calculate_coherence_trend()
        }
        
        return analysis
        
    def _analyze_pattern_emergence(self, phenomena: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze pattern emergence from phenomena"""
        
        pattern_types = {}
        significance_scores = []
        
        for phenomenon in phenomena:
            ptype = phenomenon.get('phenomenon_type', 'unknown')
            if ptype not in pattern_types:
                pattern_types[ptype] = 0
            pattern_types[ptype] += 1
            
            significance_scores.append(phenomenon.get('significance_score', 0.5))
            
        analysis = {
            'pattern_types': pattern_types,
            'average_significance': float(np.mean(significance_scores)) if significance_scores else 0.0,
            'max_significance': float(np.max(significance_scores)) if significance_scores else 0.0,
            'emergence_rate': len(phenomena) / max(1, len(phenomena))  # Simplified rate
        }
        
        return analysis
        
    def _collect_agent_insights(self) -> List[Dict[str, Any]]:
        """Collect insights from all agents"""
        insights = []
        
        for agent in self.agent_network.agents.values():
            agent_insights = agent.generate_insights()
            for insight in agent_insights:
                insight['agent_id'] = agent.agent_id
                insight['agent_type'] = agent.agent_type.value
                insights.append(insight)
                
        self.metrics['agent_insights'] += len(insights)
        return insights
        
    def _calculate_coherence_trend(self) -> str:
        """Calculate coherence trend"""
        # Simple trend calculation - can be improved with historical data
        current_coherence = self.metrics['system_coherence']
        
        if current_coherence > 0.8:
            return "increasing"
        elif current_coherence > 0.5:
            return "stable"
        else:
            return "decreasing"
            
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        
        status = {
            'system_id': self.system_id,
            'created_at': self.created_at.isoformat(),
            'initialized': self.initialized,
            'running': self.running,
            'simulation_time': self.simulation_time,
            'metrics': self.metrics.copy()
        }
        
        if self.initialized:
            status.update({
                'tensor_field_size': len(self.tensor_field_model.tensor_field.field_values),
                'gradient_fields': len(self.gradient_system.current_gradients),
                'coupling_operators': len(self.coupling_network.coupling_history),
                'atomspace_atoms': len(self.atomspace.atoms),
                'active_agents': len(self.agent_network.agents),
                'atomspace_stats': self.atomspace.get_atomspace_statistics(),
                'agent_network_stats': self.agent_network.get_network_status()
            })
            
        return status
        
    def export_system_state(self, filepath: str):
        """Export complete system state"""
        
        export_data = {
            'system_status': self.get_system_status(),
            'tensor_field_data': self._export_tensor_field_data(),
            'gradient_system_data': self._export_gradient_system_data(),
            'coupling_network_data': self._export_coupling_network_data()
        }
        
        # Export atomspace separately
        atomspace_filepath = filepath.replace('.json', '_atomspace.json')
        self.atomspace.export_atomspace(atomspace_filepath)
        export_data['atomspace_file'] = atomspace_filepath
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
            
        logger.info(f"System state exported to {filepath}")
        
    def _export_tensor_field_data(self) -> Dict[str, Any]:
        """Export tensor field data"""
        if not self.tensor_field_model:
            return {}
            
        return {
            'model_id': self.tensor_field_model.model_id,
            'field_values_count': len(self.tensor_field_model.tensor_field.field_values),
            'spatial_points': len(self.tensor_field_model.tensor_field.spatial_field),
            'temporal_points': len(self.tensor_field_model.tensor_field.temporal_field)
        }
        
    def _export_gradient_system_data(self) -> Dict[str, Any]:
        """Export gradient system data"""
        if not self.gradient_system:
            return {}
            
        return {
            'system_id': self.gradient_system.system_id,
            'gradient_types': [gt.value for gt in self.gradient_system.current_gradients.keys()],
            'transport_coefficients': self.gradient_system.calculate_transport_coefficients()
        }
        
    def _export_coupling_network_data(self) -> Dict[str, Any]:
        """Export coupling network data"""
        if not self.coupling_network:
            return {}
            
        return {
            'network_id': self.coupling_network.network_id,
            'coupling_history_length': len(self.coupling_network.coupling_history),
            'network_statistics': self.coupling_network.get_network_statistics()
        }

def create_multiscale_skin_system(config: Dict[str, Any] = None) -> MultiscaleSkinOpenCogSystem:
    """Create and initialize complete multiscale skin system"""
    
    logger.info("Creating MultiscaleSkinOpenCogSystem...")
    
    system = MultiscaleSkinOpenCogSystem()
    system.initialize_system(config)
    
    logger.info("MultiscaleSkinOpenCogSystem created successfully!")
    
    return system

def run_example_simulation(duration: float = 1.0, dt: float = 0.01) -> Dict[str, Any]:
    """Run example simulation of the complete system"""
    
    logger.info(f"Running example simulation for {duration}s...")
    
    # Create system
    system = create_multiscale_skin_system()
    
    # Start system
    system.start_system()
    
    try:
        # Run simulation
        results = system.simulate_time_series(duration, dt)
        
        # Analyze emergent behavior
        emergence_analysis = system.analyze_emergent_behavior(duration)
        
        # Get final system status
        final_status = system.get_system_status()
        
        simulation_summary = {
            'simulation_duration': duration,
            'time_steps': len(results),
            'final_status': final_status,
            'emergence_analysis': emergence_analysis,
            'sample_results': results[-5:] if len(results) >= 5 else results  # Last 5 steps
        }
        
        logger.info("Example simulation completed successfully!")
        
        return simulation_summary
        
    finally:
        # Always stop system
        system.stop_system()

if __name__ == "__main__":
    # Run example simulation when script is executed directly
    results = run_example_simulation(duration=0.5, dt=0.01)
    
    print("\n=== Multiscale Skin Model - OpenCog Integration Results ===")
    print(f"Simulation completed: {results['time_steps']} steps")
    print(f"Final system coherence: {results['final_status']['metrics']['system_coherence']:.3f}")
    print(f"Patterns detected: {results['final_status']['metrics']['patterns_detected']}")
    print(f"Emergent phenomena: {results['final_status']['metrics']['emergent_phenomena']}")
    print(f"Agent insights: {results['final_status']['metrics']['agent_insights']}")
    print("\nIntegration successful! ✅")

