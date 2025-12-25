"""
Multiscale Skin Model - Cross-Scale Coupling Operators
======================================================

This module implements cross-scale coupling operators that enable information
flow between molecular, cellular, tissue, and organ scales in the skin model.

Author: Manus AI
Date: July 17, 2025
"""

import numpy as np
import jax
import jax.numpy as jnp
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import uuid
from abc import ABC, abstractmethod

from tensor_field import ScaleLevel, TensorField
from scale_mappings import MolecularState, CellularState, TissueState

class CouplingType(Enum):
    """Types of cross-scale coupling"""
    UPSCALING = "upscaling"          # Lower to higher scale
    DOWNSCALING = "downscaling"      # Higher to lower scale
    BIDIRECTIONAL = "bidirectional"  # Both directions
    RESONANT = "resonant"            # Scale-specific resonance

class CouplingMechanism(Enum):
    """Mechanisms of cross-scale coupling"""
    DIFFUSION = "diffusion"                    # Diffusive transport
    REACTION = "reaction"                      # Chemical reactions
    MECHANICAL = "mechanical"                  # Mechanical forces
    ELECTRICAL = "electrical"                  # Electrical fields
    PHASE_TRANSITION = "phase_transition"      # Phase changes
    SELF_ORGANIZATION = "self_organization"    # Emergent organization

@dataclass
class CouplingParameters:
    """Parameters for cross-scale coupling"""
    coupling_strength: float
    coupling_range: float        # Spatial range of coupling
    time_scale: float           # Characteristic time scale
    nonlinearity: float         # Nonlinear coupling strength
    threshold: float            # Activation threshold
    saturation: float           # Saturation level
    
    def to_tensor_representation(self) -> jnp.ndarray:
        """Convert to tensor representation"""
        return jnp.array([
            self.coupling_strength,
            self.coupling_range,
            self.time_scale,
            self.nonlinearity,
            self.threshold,
            self.saturation
        ])

class CrossScaleCouplingOperator(ABC):
    """Abstract base class for cross-scale coupling operators"""
    
    def __init__(self, source_scale: ScaleLevel, target_scale: ScaleLevel,
                 coupling_type: CouplingType, mechanism: CouplingMechanism):
        self.operator_id = str(uuid.uuid4())
        self.source_scale = source_scale
        self.target_scale = target_scale
        self.coupling_type = coupling_type
        self.mechanism = mechanism
        
        # Coupling parameters
        self.parameters = CouplingParameters(
            coupling_strength=1.0,
            coupling_range=1.0,
            time_scale=1.0,
            nonlinearity=0.0,
            threshold=0.0,
            saturation=1.0
        )
        
    @abstractmethod
    def apply_coupling(self, source_field: jnp.ndarray, target_field: jnp.ndarray) -> jnp.ndarray:
        """Apply coupling transformation"""
        pass
        
    @abstractmethod
    def compute_coupling_strength(self, source_field: jnp.ndarray, target_field: jnp.ndarray) -> float:
        """Compute effective coupling strength"""
        pass

class MolecularToCellularCoupling(CrossScaleCouplingOperator):
    """
    Coupling from molecular to cellular scale
    
    Implements how molecular concentrations and activities influence
    cellular processes like proliferation, differentiation, and metabolism.
    """
    
    def __init__(self):
        super().__init__(
            ScaleLevel.MOLECULAR, 
            ScaleLevel.CELLULAR,
            CouplingType.UPSCALING,
            CouplingMechanism.REACTION
        )
        
        # Molecular influence matrices
        self.concentration_to_proliferation = jnp.array([
            [0.5, 0.3, 0.2, 0.1],  # Water, protein, lipid, other
            [0.2, 0.4, 0.3, 0.1],  # Different cell responses
            [0.1, 0.2, 0.6, 0.1],
            [0.3, 0.3, 0.2, 0.2]
        ])
        
        self.concentration_to_differentiation = jnp.array([
            [0.2, 0.3, 0.4, 0.1],
            [0.4, 0.2, 0.3, 0.1],
            [0.3, 0.4, 0.2, 0.1],
            [0.1, 0.1, 0.1, 0.7]
        ])
        
        # Threshold concentrations for cellular responses
        self.response_thresholds = jnp.array([0.1, 0.05, 0.02, 0.01])
        
    def apply_coupling(self, molecular_field: jnp.ndarray, cellular_field: jnp.ndarray) -> jnp.ndarray:
        """Apply molecular to cellular coupling"""
        
        # Normalize molecular concentrations
        normalized_molecular = molecular_field / (jnp.max(molecular_field) + 1e-8)
        
        # Apply threshold activation
        activated_molecular = jnp.where(
            normalized_molecular > self.response_thresholds,
            normalized_molecular,
            0.0
        )
        
        # Compute proliferation response
        proliferation_response = jnp.dot(self.concentration_to_proliferation, activated_molecular)
        
        # Compute differentiation response
        differentiation_response = jnp.dot(self.concentration_to_differentiation, activated_molecular)
        
        # Combine responses with nonlinear coupling
        nonlinear_factor = 1.0 + self.parameters.nonlinearity * jnp.sum(activated_molecular)
        
        coupled_cellular = cellular_field + self.parameters.coupling_strength * nonlinear_factor * (
            proliferation_response + differentiation_response
        )
        
        # Apply saturation
        coupled_cellular = jnp.tanh(coupled_cellular / self.parameters.saturation) * self.parameters.saturation
        
        return coupled_cellular
        
    def compute_coupling_strength(self, molecular_field: jnp.ndarray, cellular_field: jnp.ndarray) -> float:
        """Compute effective coupling strength"""
        molecular_activity = jnp.mean(molecular_field)
        cellular_responsiveness = jnp.mean(jnp.abs(jnp.gradient(cellular_field)))
        
        effective_strength = self.parameters.coupling_strength * molecular_activity * cellular_responsiveness
        return float(effective_strength)
        
    def compute_molecular_feedback(self, cellular_field: jnp.ndarray) -> jnp.ndarray:
        """Compute feedback from cellular to molecular scale"""
        # Cellular activity affects molecular consumption
        consumption_rate = 0.1 * jnp.sum(cellular_field)
        
        # Cellular metabolism produces molecular byproducts
        production_rate = 0.05 * jnp.mean(cellular_field)
        
        molecular_feedback = jnp.array([
            -consumption_rate,  # Water consumption
            -0.5 * consumption_rate,  # Protein consumption
            production_rate,    # Lipid production
            0.2 * production_rate   # Other metabolites
        ])
        
        return molecular_feedback

class CellularToTissueCoupling(CrossScaleCouplingOperator):
    """
    Coupling from cellular to tissue scale
    
    Implements how cellular organization and behavior create
    tissue-level properties and emergent functions.
    """
    
    def __init__(self):
        super().__init__(
            ScaleLevel.CELLULAR,
            ScaleLevel.TISSUE,
            CouplingType.UPSCALING,
            CouplingMechanism.SELF_ORGANIZATION
        )
        
        # Cellular contribution to tissue properties
        self.cell_density_to_thickness = 0.01  # μm per cell/cm²
        self.differentiation_to_barrier = 0.8
        self.proliferation_to_renewal = 0.5
        
        # Mechanical coupling parameters
        self.mechanical_coupling_matrix = jnp.array([
            [0.7, 0.2, 0.1],  # Stiffness contributions
            [0.3, 0.5, 0.2],  # Elasticity contributions
            [0.1, 0.3, 0.6]   # Viscosity contributions
        ])
        
    def apply_coupling(self, cellular_field: jnp.ndarray, tissue_field: jnp.ndarray) -> jnp.ndarray:
        """Apply cellular to tissue coupling"""
        
        # Extract cellular properties (assuming structured field)
        cell_density = cellular_field[0] if len(cellular_field) > 0 else 0.0
        proliferation_rate = cellular_field[1] if len(cellular_field) > 1 else 0.0
        differentiation_state = cellular_field[2] if len(cellular_field) > 2 else 0.0
        
        # Compute tissue thickness from cellular density
        thickness_contribution = self.cell_density_to_thickness * cell_density * (1 + proliferation_rate)
        
        # Compute barrier function from differentiation
        barrier_contribution = self.differentiation_to_barrier * differentiation_state
        
        # Compute mechanical properties
        mechanical_properties = jnp.dot(self.mechanical_coupling_matrix, cellular_field[:3])
        
        # Update tissue field
        tissue_updates = jnp.array([
            thickness_contribution,
            barrier_contribution,
            mechanical_properties[0],  # Stiffness
            mechanical_properties[1],  # Elasticity
            mechanical_properties[2]   # Viscosity
        ])
        
        # Ensure tissue field has correct size
        if len(tissue_field) < len(tissue_updates):
            tissue_field = jnp.pad(tissue_field, (0, len(tissue_updates) - len(tissue_field)))
        
        coupled_tissue = tissue_field[:len(tissue_updates)] + \
                        self.parameters.coupling_strength * tissue_updates
        
        return coupled_tissue
        
    def compute_coupling_strength(self, cellular_field: jnp.ndarray, tissue_field: jnp.ndarray) -> float:
        """Compute effective coupling strength"""
        cellular_organization = jnp.std(cellular_field)  # Higher std = more organized
        tissue_responsiveness = jnp.mean(jnp.abs(tissue_field))
        
        effective_strength = self.parameters.coupling_strength * cellular_organization * tissue_responsiveness
        return float(effective_strength)
        
    def compute_emergent_properties(self, cellular_field: jnp.ndarray) -> Dict[str, float]:
        """Compute emergent tissue properties from cellular organization"""
        
        # Barrier function emergence
        barrier_emergence = float(jnp.mean(cellular_field) * jnp.std(cellular_field))
        
        # Mechanical integrity emergence
        mechanical_emergence = float(jnp.sum(cellular_field**2))
        
        # Self-healing capacity emergence
        healing_emergence = float(jnp.max(cellular_field) - jnp.min(cellular_field))
        
        return {
            'barrier_emergence': barrier_emergence,
            'mechanical_emergence': mechanical_emergence,
            'healing_emergence': healing_emergence
        }

class TissueToOrganCoupling(CrossScaleCouplingOperator):
    """
    Coupling from tissue to organ scale
    
    Implements how tissue properties integrate to create
    organ-level functions and systemic responses.
    """
    
    def __init__(self):
        super().__init__(
            ScaleLevel.TISSUE,
            ScaleLevel.ORGAN,
            CouplingType.UPSCALING,
            CouplingMechanism.MECHANICAL
        )
        
        # Tissue integration weights
        self.tissue_weights = jnp.array([0.4, 0.3, 0.2, 0.1])  # Different tissue contributions
        
        # Systemic response parameters
        self.homeostatic_setpoints = jnp.array([37.0, 7.4, 0.5, 1.0])  # Temperature, pH, hydration, barrier
        self.adaptation_rates = jnp.array([0.1, 0.05, 0.2, 0.15])
        
    def apply_coupling(self, tissue_field: jnp.ndarray, organ_field: jnp.ndarray) -> jnp.ndarray:
        """Apply tissue to organ coupling"""
        
        # Integrate tissue properties with weights
        integrated_properties = jnp.dot(self.tissue_weights[:len(tissue_field)], tissue_field)
        
        # Compute homeostatic responses
        homeostatic_responses = self.adaptation_rates * (
            self.homeostatic_setpoints - organ_field[:len(self.homeostatic_setpoints)]
        )
        
        # Apply systemic feedback
        systemic_feedback = self.parameters.coupling_strength * (
            integrated_properties + jnp.sum(homeostatic_responses)
        )
        
        # Update organ field
        coupled_organ = organ_field + systemic_feedback * jnp.ones_like(organ_field)
        
        return coupled_organ
        
    def compute_coupling_strength(self, tissue_field: jnp.ndarray, organ_field: jnp.ndarray) -> float:
        """Compute effective coupling strength"""
        tissue_coherence = 1.0 / (1.0 + jnp.var(tissue_field))
        organ_stability = 1.0 / (1.0 + jnp.var(organ_field))
        
        effective_strength = self.parameters.coupling_strength * tissue_coherence * organ_stability
        return float(effective_strength)

class ResonantCoupling(CrossScaleCouplingOperator):
    """
    Resonant coupling between scales
    
    Implements frequency-dependent coupling that creates resonance
    between characteristic frequencies at different scales.
    """
    
    def __init__(self, source_scale: ScaleLevel, target_scale: ScaleLevel):
        super().__init__(
            source_scale,
            target_scale,
            CouplingType.RESONANT,
            CouplingMechanism.ELECTRICAL
        )
        
        # Resonant frequencies for different scales (Hz)
        self.resonant_frequencies = {
            ScaleLevel.MOLECULAR: 1e12,
            ScaleLevel.CELLULAR: 1e-3,
            ScaleLevel.TISSUE: 1e-6,
            ScaleLevel.ORGAN: 1e-5  # Circadian frequency
        }
        
        # Quality factors for resonance
        self.quality_factors = {
            ScaleLevel.MOLECULAR: 10.0,
            ScaleLevel.CELLULAR: 5.0,
            ScaleLevel.TISSUE: 3.0,
            ScaleLevel.ORGAN: 2.0
        }
        
    def apply_coupling(self, source_field: jnp.ndarray, target_field: jnp.ndarray) -> jnp.ndarray:
        """Apply resonant coupling"""
        
        # Compute frequency content of source field
        source_fft = jnp.fft.fft(source_field)
        frequencies = jnp.fft.fftfreq(len(source_field))
        
        # Find resonant frequency components
        source_freq = self.resonant_frequencies[self.source_scale]
        target_freq = self.resonant_frequencies[self.target_scale]
        
        # Resonance condition: frequency matching within quality factor
        resonance_condition = jnp.abs(frequencies - target_freq / source_freq) < \
                             1.0 / self.quality_factors[self.target_scale]
        
        # Apply resonant amplification
        amplified_fft = jnp.where(
            resonance_condition,
            source_fft * self.parameters.coupling_strength,
            source_fft
        )
        
        # Convert back to spatial domain
        resonant_field = jnp.real(jnp.fft.ifft(amplified_fft))
        
        # Add to target field
        coupled_target = target_field + resonant_field[:len(target_field)]
        
        return coupled_target
        
    def compute_coupling_strength(self, source_field: jnp.ndarray, target_field: jnp.ndarray) -> float:
        """Compute resonant coupling strength"""
        
        # Compute spectral overlap
        source_fft = jnp.fft.fft(source_field)
        target_fft = jnp.fft.fft(target_field)
        
        spectral_overlap = jnp.abs(jnp.sum(jnp.conj(source_fft) * target_fft))
        normalization = jnp.sqrt(jnp.sum(jnp.abs(source_fft)**2) * jnp.sum(jnp.abs(target_fft)**2))
        
        resonance_strength = spectral_overlap / (normalization + 1e-8)
        
        return float(self.parameters.coupling_strength * resonance_strength)

class MultiscaleCouplingNetwork:
    """
    Complete multiscale coupling network
    
    Integrates all cross-scale coupling operators to create a unified
    multiscale coupling system for skin dynamics.
    """
    
    def __init__(self):
        self.network_id = str(uuid.uuid4())
        
        # Coupling operators
        self.mol_to_cell = MolecularToCellularCoupling()
        self.cell_to_tissue = CellularToTissueCoupling()
        self.tissue_to_organ = TissueToOrganCoupling()
        
        # Resonant couplings
        self.resonant_couplings = [
            ResonantCoupling(ScaleLevel.MOLECULAR, ScaleLevel.CELLULAR),
            ResonantCoupling(ScaleLevel.CELLULAR, ScaleLevel.TISSUE),
            ResonantCoupling(ScaleLevel.TISSUE, ScaleLevel.ORGAN)
        ]
        
        # Network state
        self.scale_fields = {
            ScaleLevel.MOLECULAR: jnp.zeros(4),
            ScaleLevel.CELLULAR: jnp.zeros(6),
            ScaleLevel.TISSUE: jnp.zeros(5),
            ScaleLevel.ORGAN: jnp.zeros(4)
        }
        
        # Coupling history for analysis
        self.coupling_history: List[Dict[str, Any]] = []
        
    def initialize_fields(self, molecular_field: jnp.ndarray, cellular_field: jnp.ndarray,
                         tissue_field: jnp.ndarray, organ_field: jnp.ndarray):
        """Initialize scale fields"""
        self.scale_fields[ScaleLevel.MOLECULAR] = molecular_field
        self.scale_fields[ScaleLevel.CELLULAR] = cellular_field
        self.scale_fields[ScaleLevel.TISSUE] = tissue_field
        self.scale_fields[ScaleLevel.ORGAN] = organ_field
        
    def apply_all_couplings(self, coupling_strength: float = 1.0) -> Dict[ScaleLevel, jnp.ndarray]:
        """Apply all coupling operators"""
        
        # Store initial fields
        initial_fields = {k: v.copy() for k, v in self.scale_fields.items()}
        
        # Apply upscaling couplings
        self.scale_fields[ScaleLevel.CELLULAR] = self.mol_to_cell.apply_coupling(
            self.scale_fields[ScaleLevel.MOLECULAR],
            self.scale_fields[ScaleLevel.CELLULAR]
        )
        
        self.scale_fields[ScaleLevel.TISSUE] = self.cell_to_tissue.apply_coupling(
            self.scale_fields[ScaleLevel.CELLULAR],
            self.scale_fields[ScaleLevel.TISSUE]
        )
        
        self.scale_fields[ScaleLevel.ORGAN] = self.tissue_to_organ.apply_coupling(
            self.scale_fields[ScaleLevel.TISSUE],
            self.scale_fields[ScaleLevel.ORGAN]
        )
        
        # Apply resonant couplings
        for resonant_coupling in self.resonant_couplings:
            source_field = self.scale_fields[resonant_coupling.source_scale]
            target_field = self.scale_fields[resonant_coupling.target_scale]
            
            self.scale_fields[resonant_coupling.target_scale] = resonant_coupling.apply_coupling(
                source_field, target_field
            )
            
        # Record coupling operation
        self._record_coupling_operation(initial_fields, self.scale_fields, coupling_strength)
        
        return self.scale_fields.copy()
        
    def compute_coupling_strengths(self) -> Dict[str, float]:
        """Compute all coupling strengths"""
        strengths = {}
        
        strengths['mol_to_cell'] = self.mol_to_cell.compute_coupling_strength(
            self.scale_fields[ScaleLevel.MOLECULAR],
            self.scale_fields[ScaleLevel.CELLULAR]
        )
        
        strengths['cell_to_tissue'] = self.cell_to_tissue.compute_coupling_strength(
            self.scale_fields[ScaleLevel.CELLULAR],
            self.scale_fields[ScaleLevel.TISSUE]
        )
        
        strengths['tissue_to_organ'] = self.tissue_to_organ.compute_coupling_strength(
            self.scale_fields[ScaleLevel.TISSUE],
            self.scale_fields[ScaleLevel.ORGAN]
        )
        
        # Resonant coupling strengths
        for i, resonant_coupling in enumerate(self.resonant_couplings):
            source_field = self.scale_fields[resonant_coupling.source_scale]
            target_field = self.scale_fields[resonant_coupling.target_scale]
            
            strengths[f'resonant_{i}'] = resonant_coupling.compute_coupling_strength(
                source_field, target_field
            )
            
        return strengths
        
    def evolve_coupled_system(self, time_steps: int, dt: float) -> List[Dict[ScaleLevel, jnp.ndarray]]:
        """Evolve coupled multiscale system over time"""
        trajectory = [self.scale_fields.copy()]
        
        for step in range(time_steps):
            # Apply couplings
            self.apply_all_couplings()
            
            # Simple temporal evolution (can be made more sophisticated)
            for scale in self.scale_fields:
                self.scale_fields[scale] *= jnp.exp(-dt / 1000.0)  # Decay
                
            trajectory.append(self.scale_fields.copy())
            
        return trajectory
        
    def _record_coupling_operation(self, initial_fields: Dict[ScaleLevel, jnp.ndarray],
                                 final_fields: Dict[ScaleLevel, jnp.ndarray],
                                 coupling_strength: float):
        """Record coupling operation for analysis"""
        
        # Compute field changes
        field_changes = {}
        for scale in initial_fields:
            change = jnp.linalg.norm(final_fields[scale] - initial_fields[scale])
            field_changes[scale.value] = float(change)
            
        record = {
            'timestamp': len(self.coupling_history),
            'coupling_strength': coupling_strength,
            'field_changes': field_changes,
            'total_change': sum(field_changes.values())
        }
        
        self.coupling_history.append(record)
        
    def get_network_statistics(self) -> Dict[str, Any]:
        """Get network statistics"""
        if not self.coupling_history:
            return {}
            
        total_changes = [record['total_change'] for record in self.coupling_history]
        
        return {
            'network_id': self.network_id,
            'total_operations': len(self.coupling_history),
            'average_change': float(np.mean(total_changes)),
            'change_variance': float(np.var(total_changes)),
            'coupling_strengths': self.compute_coupling_strengths()
        }

def create_example_coupling_network() -> MultiscaleCouplingNetwork:
    """Create example coupling network for testing"""
    network = MultiscaleCouplingNetwork()
    
    # Initialize with example fields
    molecular_field = jnp.array([0.5, 0.3, 0.2, 0.1])
    cellular_field = jnp.array([100.0, 0.1, 0.8, 0.5, 0.3, 0.2])
    tissue_field = jnp.array([50.0, 1e-6, 1e6, 0.8, 10.0])
    organ_field = jnp.array([37.0, 7.4, 0.5, 1.0])
    
    network.initialize_fields(molecular_field, cellular_field, tissue_field, organ_field)
    
    return network

