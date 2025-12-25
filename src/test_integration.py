"""
Integration Tests for Multiscale Skin Model - OpenCog Integration
================================================================

This module contains comprehensive integration tests for the multiscale skin model
integrated with OpenCog Unified Base.

Author: Manus AI
Date: July 17, 2025
"""

import sys
import os
import unittest
import numpy as np
import jax.numpy as jnp
from datetime import datetime

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import system components
from main_integration import MultiscaleSkinOpenCogSystem, create_multiscale_skin_system
from tensor_field import SkinTensorFieldModel, ScaleLevel
from gradient_dynamics import CoupledGradientSystem, GradientType
from cross_scale_coupling import MultiscaleCouplingNetwork
from atomspace_bridge import SkinModelAtomspace, AtomType
from cognitive_agents import CognitiveAgentNetwork, AgentType

class TestSystemInitialization(unittest.TestCase):
    """Test system initialization and basic functionality"""
    
    def setUp(self):
        """Set up test environment"""
        self.system = MultiscaleSkinOpenCogSystem()
        
    def test_system_creation(self):
        """Test that system can be created successfully"""
        self.assertIsNotNone(self.system)
        self.assertIsNotNone(self.system.system_id)
        self.assertFalse(self.system.initialized)
        self.assertFalse(self.system.running)
        
    def test_system_initialization(self):
        """Test that system can be initialized with all components"""
        self.system.initialize_system()
        
        self.assertTrue(self.system.initialized)
        self.assertIsNotNone(self.system.tensor_field_model)
        self.assertIsNotNone(self.system.multiscale_mapper)
        self.assertIsNotNone(self.system.gradient_system)
        self.assertIsNotNone(self.system.coupling_network)
        self.assertIsNotNone(self.system.atomspace)
        self.assertIsNotNone(self.system.agent_network)
        
    def test_system_start_stop(self):
        """Test that system can be started and stopped"""
        self.system.initialize_system()
        
        # Test starting
        self.system.start_system()
        self.assertTrue(self.system.running)
        
        # Test stopping
        self.system.stop_system()
        self.assertFalse(self.system.running)

class TestTensorFieldModel(unittest.TestCase):
    """Test tensor field model functionality"""
    
    def setUp(self):
        """Set up tensor field model"""
        self.model = SkinTensorFieldModel()
        self.model.initialize_standard_skin_model()
        
    def test_tensor_field_creation(self):
        """Test tensor field creation and initialization"""
        self.assertIsNotNone(self.model.tensor_field)
        self.assertGreater(len(self.model.tensor_field.spatial_field), 0)
        self.assertGreater(len(self.model.tensor_field.temporal_field), 0)
        self.assertGreater(len(self.model.tensor_field.field_values), 0)
        
    def test_scale_levels(self):
        """Test that all scale levels are represented"""
        scales_present = set()
        for coord in self.model.tensor_field.spatial_field.values():
            scales_present.add(coord.scale)
            
        expected_scales = {ScaleLevel.MOLECULAR, ScaleLevel.CELLULAR, 
                          ScaleLevel.TISSUE, ScaleLevel.ORGAN}
        self.assertTrue(expected_scales.issubset(scales_present))
        
    def test_field_value_properties(self):
        """Test properties of field values"""
        for field_value in self.model.tensor_field.field_values.values():
            self.assertIsInstance(field_value, jnp.ndarray)
            self.assertGreater(len(field_value), 0)
            self.assertTrue(jnp.all(jnp.isfinite(field_value)))

class TestGradientDynamics(unittest.TestCase):
    """Test gradient dynamics functionality"""
    
    def setUp(self):
        """Set up gradient system"""
        self.gradient_system = CoupledGradientSystem()
        self.gradient_system.initialize_gradients(spatial_points=50)
        
    def test_gradient_initialization(self):
        """Test gradient field initialization"""
        expected_gradients = {GradientType.PH, GradientType.WATER_ACTIVITY, 
                            GradientType.LIPID_CONCENTRATION}
        
        self.assertEqual(set(self.gradient_system.current_gradients.keys()), 
                        expected_gradients)
        
        for gradient_field in self.gradient_system.current_gradients.values():
            self.assertIsInstance(gradient_field, jnp.ndarray)
            self.assertEqual(len(gradient_field), 50)
            self.assertTrue(jnp.all(jnp.isfinite(gradient_field)))
            
    def test_gradient_evolution(self):
        """Test gradient system evolution"""
        initial_gradients = {k: v.copy() for k, v in self.gradient_system.current_gradients.items()}
        
        # Evolve system
        evolved_gradients = self.gradient_system.evolve_coupled_system(dt=0.01)
        
        # Check that gradients have changed
        for gradient_type in initial_gradients:
            initial = initial_gradients[gradient_type]
            evolved = evolved_gradients[gradient_type]
            
            # Should be different but finite
            self.assertFalse(jnp.allclose(initial, evolved))
            self.assertTrue(jnp.all(jnp.isfinite(evolved)))
            
    def test_transport_coefficients(self):
        """Test transport coefficient calculation"""
        coefficients = self.gradient_system.calculate_transport_coefficients()
        
        expected_keys = {'pH_permeability', 'water_diffusivity', 'barrier_effectiveness'}
        self.assertEqual(set(coefficients.keys()), expected_keys)
        
        for coeff in coefficients.values():
            self.assertIsInstance(coeff, jnp.ndarray)
            self.assertTrue(jnp.all(jnp.isfinite(coeff)))
            self.assertTrue(jnp.all(coeff >= 0))  # Physical coefficients should be non-negative

class TestCrossScaleCoupling(unittest.TestCase):
    """Test cross-scale coupling functionality"""
    
    def setUp(self):
        """Set up coupling network"""
        self.coupling_network = MultiscaleCouplingNetwork()
        
        # Initialize with test fields
        molecular_field = jnp.array([0.5, 0.3, 0.2, 0.1])
        cellular_field = jnp.array([100.0, 0.1, 0.8, 0.5, 0.3, 0.2])
        tissue_field = jnp.array([50.0, 1e-6, 1e6, 0.8, 10.0])
        organ_field = jnp.array([37.0, 7.4, 0.5, 1.0])
        
        self.coupling_network.initialize_fields(
            molecular_field, cellular_field, tissue_field, organ_field
        )
        
    def test_coupling_initialization(self):
        """Test coupling network initialization"""
        self.assertIsNotNone(self.coupling_network.mol_to_cell)
        self.assertIsNotNone(self.coupling_network.cell_to_tissue)
        self.assertIsNotNone(self.coupling_network.tissue_to_organ)
        
        # Check that fields are initialized
        for scale_level in [ScaleLevel.MOLECULAR, ScaleLevel.CELLULAR, 
                           ScaleLevel.TISSUE, ScaleLevel.ORGAN]:
            self.assertIn(scale_level, self.coupling_network.scale_fields)
            field = self.coupling_network.scale_fields[scale_level]
            self.assertIsInstance(field, jnp.ndarray)
            self.assertGreater(len(field), 0)
            
    def test_coupling_application(self):
        """Test coupling operator application"""
        initial_fields = {k: v.copy() for k, v in self.coupling_network.scale_fields.items()}
        
        # Apply couplings
        coupled_fields = self.coupling_network.apply_all_couplings()
        
        # Check that fields have changed
        for scale_level in initial_fields:
            initial = initial_fields[scale_level]
            coupled = coupled_fields[scale_level]
            
            # Fields should be different but finite
            self.assertFalse(jnp.allclose(initial, coupled, rtol=1e-10))
            self.assertTrue(jnp.all(jnp.isfinite(coupled)))
            
    def test_coupling_strengths(self):
        """Test coupling strength calculation"""
        strengths = self.coupling_network.compute_coupling_strengths()
        
        expected_keys = {'mol_to_cell', 'cell_to_tissue', 'tissue_to_organ'}
        self.assertTrue(expected_keys.issubset(set(strengths.keys())))
        
        for strength in strengths.values():
            self.assertIsInstance(strength, float)
            self.assertTrue(np.isfinite(strength))
            self.assertGreaterEqual(strength, 0.0)

class TestAtomspaceBridge(unittest.TestCase):
    """Test atomspace bridge functionality"""
    
    def setUp(self):
        """Set up atomspace"""
        self.atomspace = SkinModelAtomspace()
        
    def test_atomspace_creation(self):
        """Test atomspace creation and initialization"""
        self.assertIsNotNone(self.atomspace.atomspace_id)
        self.assertGreater(len(self.atomspace.atoms), 0)  # Should have base structure
        
        # Check for base scale nodes
        scale_atoms = self.atomspace.get_atoms_by_type(AtomType.SCALE_NODE)
        self.assertGreater(len(scale_atoms), 0)
        
        # Check for base concept nodes
        concept_atoms = self.atomspace.get_atoms_by_type(AtomType.CONCEPT_NODE)
        self.assertGreater(len(concept_atoms), 0)
        
    def test_pattern_detection(self):
        """Test pattern detection functionality"""
        # Add some test tensor links
        from atomspace_bridge import AtomspaceAtom
        
        for i in range(5):
            tensor_atom = AtomspaceAtom(
                atom_type=AtomType.TENSOR_LINK,
                name=f"test_tensor_{i}",
                uuid=f"test_uuid_{i}",
                truth_value=(0.8, 0.9),
                attention_value=0.7,
                values={'field_value': [0.5 + 0.1*i, 0.3, 0.2]},
                outgoing_set=[]
            )
            self.atomspace._add_atom(tensor_atom)
            
        # Detect patterns
        patterns = self.atomspace.detect_emergent_patterns(similarity_threshold=0.5)
        
        # Should detect some patterns
        self.assertIsInstance(patterns, list)
        
    def test_emergent_phenomena_observation(self):
        """Test emergent phenomena observation"""
        phenomenon_id = self.atomspace.observe_emergent_phenomena(
            "test_phenomenon",
            "Test emergent phenomenon",
            {"test_data": 123}
        )
        
        self.assertIsNotNone(phenomenon_id)
        
        # Check that phenomenon was recorded
        phenomena = self.atomspace.query_emergent_phenomena()
        self.assertGreater(len(phenomena), 0)
        
        # Find our phenomenon
        our_phenomenon = None
        for p in phenomena:
            if p['phenomenon_id'] == phenomenon_id:
                our_phenomenon = p
                break
                
        self.assertIsNotNone(our_phenomenon)
        self.assertEqual(our_phenomenon['phenomenon_type'], "test_phenomenon")

class TestCognitiveAgents(unittest.TestCase):
    """Test cognitive agent functionality"""
    
    def setUp(self):
        """Set up cognitive agent network"""
        self.atomspace = SkinModelAtomspace()
        self.agent_network = CognitiveAgentNetwork(self.atomspace)
        self.agent_network.create_standard_agent_network()
        
    def test_agent_network_creation(self):
        """Test agent network creation"""
        self.assertGreater(len(self.agent_network.agents), 0)
        
        # Check for expected agent types
        expected_types = {AgentType.DEEP_TREE_ECHO, AgentType.MARDUK, AgentType.CEO}
        actual_types = set(self.agent_network.agent_types.keys())
        self.assertTrue(expected_types.issubset(actual_types))
        
    def test_agent_properties(self):
        """Test individual agent properties"""
        for agent in self.agent_network.agents.values():
            self.assertIsNotNone(agent.agent_id)
            self.assertIsNotNone(agent.agent_type)
            self.assertIsNotNone(agent.memory)
            self.assertGreaterEqual(agent.expertise_level, 0.0)
            self.assertLessEqual(agent.expertise_level, 1.0)
            
    def test_agent_insight_generation(self):
        """Test agent insight generation"""
        for agent in self.agent_network.agents.values():
            insights = agent.generate_insights()
            self.assertIsInstance(insights, list)
            
            # Check insight structure if any insights generated
            for insight in insights:
                self.assertIn('type', insight)
                self.assertIn('description', insight)
                self.assertIn('significance', insight)
                self.assertIsInstance(insight['significance'], (int, float))

class TestFullSystemIntegration(unittest.TestCase):
    """Test full system integration"""
    
    def setUp(self):
        """Set up full system"""
        self.system = create_multiscale_skin_system()
        
    def test_system_simulation(self):
        """Test system simulation functionality"""
        self.system.start_system()
        
        try:
            # Run a short simulation
            step_result = self.system.simulate_step(dt=0.01)
            
            # Check result structure
            self.assertIn('simulation_time', step_result)
            self.assertIn('step_number', step_result)
            self.assertIn('patterns_detected', step_result)
            self.assertIn('gradient_evolution', step_result)
            self.assertIn('coupling_strengths', step_result)
            self.assertIn('system_coherence', step_result)
            
            # Check that values are reasonable
            self.assertGreater(step_result['simulation_time'], 0)
            self.assertEqual(step_result['step_number'], 1)
            self.assertGreaterEqual(step_result['patterns_detected'], 0)
            self.assertGreaterEqual(step_result['system_coherence'], 0.0)
            self.assertLessEqual(step_result['system_coherence'], 1.0)
            
        finally:
            self.system.stop_system()
            
    def test_time_series_simulation(self):
        """Test time series simulation"""
        self.system.start_system()
        
        try:
            # Run short time series
            results = self.system.simulate_time_series(duration=0.05, dt=0.01)
            
            # Should have 5 steps
            self.assertEqual(len(results), 5)
            
            # Check that simulation time increases
            for i, result in enumerate(results):
                expected_time = (i + 1) * 0.01
                self.assertAlmostEqual(result['simulation_time'], expected_time, places=10)
                
        finally:
            self.system.stop_system()
            
    def test_emergent_behavior_analysis(self):
        """Test emergent behavior analysis"""
        self.system.start_system()
        
        try:
            # Run simulation to generate some data
            self.system.simulate_time_series(duration=0.02, dt=0.01)
            
            # Analyze emergent behavior
            analysis = self.system.analyze_emergent_behavior(time_window=1.0)
            
            # Check analysis structure
            self.assertIn('time_window', analysis)
            self.assertIn('phenomena_count', analysis)
            self.assertIn('pattern_analysis', analysis)
            self.assertIn('agent_insights', analysis)
            self.assertIn('system_metrics', analysis)
            
            # Check that analysis contains reasonable values
            self.assertEqual(analysis['time_window'], 1.0)
            self.assertGreaterEqual(analysis['phenomena_count'], 0)
            self.assertIsInstance(analysis['agent_insights'], list)
            
        finally:
            self.system.stop_system()
            
    def test_system_status(self):
        """Test system status reporting"""
        status = self.system.get_system_status()
        
        # Check status structure
        self.assertIn('system_id', status)
        self.assertIn('initialized', status)
        self.assertIn('running', status)
        self.assertIn('metrics', status)
        
        # Check that system is properly initialized
        self.assertTrue(status['initialized'])
        self.assertIsNotNone(status['system_id'])

def run_performance_benchmark():
    """Run performance benchmark tests"""
    print("\n=== Performance Benchmark ===")
    
    # Create system
    system = create_multiscale_skin_system()
    system.start_system()
    
    try:
        # Benchmark simulation step
        import time
        
        step_times = []
        for i in range(10):
            start_time = time.time()
            system.simulate_step(dt=0.01)
            end_time = time.time()
            step_times.append(end_time - start_time)
            
        avg_step_time = np.mean(step_times)
        std_step_time = np.std(step_times)
        
        print(f"Average step time: {avg_step_time:.4f} ± {std_step_time:.4f} seconds")
        print(f"Estimated real-time factor: {0.01 / avg_step_time:.2f}x")
        
        # Benchmark pattern detection
        start_time = time.time()
        patterns = system.atomspace.detect_emergent_patterns()
        pattern_time = time.time() - start_time
        
        print(f"Pattern detection time: {pattern_time:.4f} seconds")
        print(f"Patterns detected: {len(patterns)}")
        
        # Memory usage
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f"Memory usage: {memory_mb:.1f} MB")
        
    finally:
        system.stop_system()

if __name__ == '__main__':
    # Run unit tests
    print("Running unit tests...")
    unittest.main(verbosity=2, exit=False)
    
    # Run performance benchmark
    run_performance_benchmark()
    
    print("\n=== All Tests Completed ===")

