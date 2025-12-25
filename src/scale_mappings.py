"""
Multiscale Skin Model - Scale Mappings
=====================================

This module implements the molecular-cellular-tissue scale mappings for the
multiscale skin model, providing translation between different scales and
their characteristic phenomena.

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

from tensor_field import ScaleLevel, TensorField, SpatialCoordinate, TemporalCoordinate

class MolecularComponent(Enum):
    """Molecular components in skin biology"""
    CERAMIDE = "ceramide"
    CHOLESTEROL = "cholesterol"
    FREE_FATTY_ACID = "free_fatty_acid"
    WATER = "water"
    PROTEIN = "protein"
    HYALURONIC_ACID = "hyaluronic_acid"
    COLLAGEN = "collagen"
    ELASTIN = "elastin"

class CellularComponent(Enum):
    """Cellular components in skin biology"""
    KERATINOCYTE = "keratinocyte"
    FIBROBLAST = "fibroblast"
    MELANOCYTE = "melanocyte"
    LANGERHANS_CELL = "langerhans_cell"
    IMMUNE_CELL = "immune_cell"
    ENDOTHELIAL_CELL = "endothelial_cell"

class TissueComponent(Enum):
    """Tissue components in skin biology"""
    STRATUM_CORNEUM = "stratum_corneum"
    EPIDERMIS = "epidermis"
    DERMIS = "dermis"
    HYPODERMIS = "hypodermis"
    HAIR_FOLLICLE = "hair_follicle"
    SEBACEOUS_GLAND = "sebaceous_gland"

@dataclass
class MolecularState:
    """State representation for molecular scale"""
    component: MolecularComponent
    concentration: float  # mol/L or mg/mL
    activity: float      # Thermodynamic activity
    mobility: float      # Diffusion coefficient (cm²/s)
    binding_affinity: Dict[str, float]  # Binding to other components
    spatial_distribution: jnp.ndarray  # 3D distribution
    
    def to_tensor_representation(self) -> jnp.ndarray:
        """Convert to tensor field representation"""
        return jnp.array([
            self.concentration,
            self.activity,
            self.mobility,
            jnp.mean(jnp.array(list(self.binding_affinity.values())))
        ])

@dataclass
class CellularState:
    """State representation for cellular scale"""
    component: CellularComponent
    cell_density: float           # cells/cm²
    proliferation_rate: float     # 1/hour
    differentiation_state: float  # 0-1 scale
    metabolic_activity: float     # Relative activity
    signaling_molecules: Dict[str, float]  # Concentration of signaling molecules
    mechanical_properties: Dict[str, float]  # Stiffness, adhesion, etc.
    
    def to_tensor_representation(self) -> jnp.ndarray:
        """Convert to tensor field representation"""
        return jnp.array([
            self.cell_density,
            self.proliferation_rate,
            self.differentiation_state,
            self.metabolic_activity,
            jnp.mean(jnp.array(list(self.signaling_molecules.values()))),
            jnp.mean(jnp.array(list(self.mechanical_properties.values())))
        ])

@dataclass
class TissueState:
    """State representation for tissue scale"""
    component: TissueComponent
    thickness: float              # micrometers
    permeability: float          # cm/s
    mechanical_modulus: float    # Pa
    barrier_function: float      # 0-1 effectiveness
    vascular_density: float      # vessels/cm²
    innervation_density: float   # nerves/cm²
    
    def to_tensor_representation(self) -> jnp.ndarray:
        """Convert to tensor field representation"""
        return jnp.array([
            self.thickness,
            self.permeability,
            self.mechanical_modulus,
            self.barrier_function,
            self.vascular_density,
            self.innervation_density
        ])

class ScaleMapping(ABC):
    """Abstract base class for scale mappings"""
    
    @abstractmethod
    def upscale(self, lower_scale_data: Any) -> Any:
        """Map from lower scale to higher scale"""
        pass
        
    @abstractmethod
    def downscale(self, higher_scale_data: Any) -> Any:
        """Map from higher scale to lower scale"""
        pass

class MolecularToCellularMapping(ScaleMapping):
    """
    Mapping from molecular scale to cellular scale
    
    Implements how molecular concentrations and activities influence
    cellular behavior and properties.
    """
    
    def __init__(self):
        self.mapping_id = str(uuid.uuid4())
        
        # Molecular influence coefficients on cellular properties
        self.concentration_to_proliferation = {
            MolecularComponent.WATER: 0.5,
            MolecularComponent.PROTEIN: 0.3,
            MolecularComponent.HYALURONIC_ACID: 0.2
        }
        
        self.concentration_to_differentiation = {
            MolecularComponent.CERAMIDE: 0.4,
            MolecularComponent.CHOLESTEROL: 0.3,
            MolecularComponent.FREE_FATTY_ACID: 0.3
        }
        
        # Threshold concentrations for cellular responses
        self.response_thresholds = {
            'proliferation_threshold': 0.1,
            'differentiation_threshold': 0.05,
            'apoptosis_threshold': 0.01
        }
        
    def upscale(self, molecular_states: List[MolecularState]) -> List[CellularState]:
        """Map molecular states to cellular states"""
        cellular_states = []
        
        # Group molecular states by spatial location
        molecular_by_location = self._group_by_location(molecular_states)
        
        for location, molecules in molecular_by_location.items():
            # Calculate cellular responses for each cell type
            for cell_type in CellularComponent:
                cellular_state = self._calculate_cellular_response(molecules, cell_type)
                cellular_states.append(cellular_state)
                
        return cellular_states
        
    def downscale(self, cellular_states: List[CellularState]) -> List[MolecularState]:
        """Map cellular states to molecular requirements"""
        molecular_requirements = []
        
        for cellular_state in cellular_states:
            # Calculate molecular requirements based on cellular activity
            requirements = self._calculate_molecular_requirements(cellular_state)
            molecular_requirements.extend(requirements)
            
        return molecular_requirements
        
    def _group_by_location(self, molecular_states: List[MolecularState]) -> Dict[str, List[MolecularState]]:
        """Group molecular states by spatial location"""
        # Simplified grouping - in practice would use spatial coordinates
        return {"default_location": molecular_states}
        
    def _calculate_cellular_response(self, molecules: List[MolecularState], 
                                   cell_type: CellularComponent) -> CellularState:
        """Calculate cellular response to molecular environment"""
        
        # Calculate proliferation rate based on molecular concentrations
        proliferation_rate = 0.0
        for molecule in molecules:
            if molecule.component in self.concentration_to_proliferation:
                coefficient = self.concentration_to_proliferation[molecule.component]
                proliferation_rate += coefficient * molecule.concentration
                
        # Calculate differentiation state
        differentiation_state = 0.0
        for molecule in molecules:
            if molecule.component in self.concentration_to_differentiation:
                coefficient = self.concentration_to_differentiation[molecule.component]
                differentiation_state += coefficient * molecule.concentration
                
        # Normalize and apply thresholds
        proliferation_rate = max(0, min(1, proliferation_rate))
        differentiation_state = max(0, min(1, differentiation_state))
        
        # Create cellular state
        return CellularState(
            component=cell_type,
            cell_density=100.0,  # Default density
            proliferation_rate=proliferation_rate,
            differentiation_state=differentiation_state,
            metabolic_activity=0.5,  # Default activity
            signaling_molecules={},
            mechanical_properties={}
        )
        
    def _calculate_molecular_requirements(self, cellular_state: CellularState) -> List[MolecularState]:
        """Calculate molecular requirements for cellular state"""
        requirements = []
        
        # Base molecular requirements for cellular maintenance
        base_requirements = {
            MolecularComponent.WATER: 0.8,
            MolecularComponent.PROTEIN: 0.1,
            MolecularComponent.HYALURONIC_ACID: 0.05
        }
        
        # Adjust requirements based on cellular activity
        activity_multiplier = 1.0 + cellular_state.metabolic_activity
        
        for component, base_conc in base_requirements.items():
            required_conc = base_conc * activity_multiplier
            
            molecular_state = MolecularState(
                component=component,
                concentration=required_conc,
                activity=0.5,
                mobility=1e-6,
                binding_affinity={},
                spatial_distribution=jnp.ones(3)
            )
            requirements.append(molecular_state)
            
        return requirements

class CellularToTissueMapping(ScaleMapping):
    """
    Mapping from cellular scale to tissue scale
    
    Implements how cellular organization and behavior create
    tissue-level properties and functions.
    """
    
    def __init__(self):
        self.mapping_id = str(uuid.uuid4())
        
        # Cellular contribution coefficients to tissue properties
        self.cell_to_thickness = {
            CellularComponent.KERATINOCYTE: 0.8,
            CellularComponent.FIBROBLAST: 0.2
        }
        
        self.cell_to_barrier = {
            CellularComponent.KERATINOCYTE: 0.9,
            CellularComponent.LANGERHANS_CELL: 0.1
        }
        
        self.cell_to_mechanical = {
            CellularComponent.FIBROBLAST: 0.7,
            CellularComponent.KERATINOCYTE: 0.3
        }
        
    def upscale(self, cellular_states: List[CellularState]) -> List[TissueState]:
        """Map cellular states to tissue states"""
        tissue_states = []
        
        # Group cellular states by tissue type
        cellular_by_tissue = self._group_by_tissue(cellular_states)
        
        for tissue_type, cells in cellular_by_tissue.items():
            tissue_state = self._calculate_tissue_properties(cells, tissue_type)
            tissue_states.append(tissue_state)
            
        return tissue_states
        
    def downscale(self, tissue_states: List[TissueState]) -> List[CellularState]:
        """Map tissue requirements to cellular specifications"""
        cellular_specifications = []
        
        for tissue_state in tissue_states:
            specifications = self._calculate_cellular_specifications(tissue_state)
            cellular_specifications.extend(specifications)
            
        return cellular_specifications
        
    def _group_by_tissue(self, cellular_states: List[CellularState]) -> Dict[TissueComponent, List[CellularState]]:
        """Group cellular states by tissue type"""
        # Simplified mapping - in practice would use spatial information
        tissue_mapping = {
            TissueComponent.EPIDERMIS: [state for state in cellular_states 
                                      if state.component == CellularComponent.KERATINOCYTE],
            TissueComponent.DERMIS: [state for state in cellular_states 
                                   if state.component == CellularComponent.FIBROBLAST]
        }
        return tissue_mapping
        
    def _calculate_tissue_properties(self, cells: List[CellularState], 
                                   tissue_type: TissueComponent) -> TissueState:
        """Calculate tissue properties from cellular states"""
        
        # Calculate thickness from cellular density and proliferation
        thickness = 0.0
        for cell in cells:
            if cell.component in self.cell_to_thickness:
                coefficient = self.cell_to_thickness[cell.component]
                thickness += coefficient * cell.cell_density * (1 + cell.proliferation_rate)
                
        # Calculate barrier function
        barrier_function = 0.0
        for cell in cells:
            if cell.component in self.cell_to_barrier:
                coefficient = self.cell_to_barrier[cell.component]
                barrier_function += coefficient * cell.differentiation_state
                
        # Calculate mechanical properties
        mechanical_modulus = 0.0
        for cell in cells:
            if cell.component in self.cell_to_mechanical:
                coefficient = self.cell_to_mechanical[cell.component]
                mechanical_modulus += coefficient * cell.metabolic_activity * 1e6  # Pa
                
        return TissueState(
            component=tissue_type,
            thickness=thickness,
            permeability=1e-6,  # Default permeability
            mechanical_modulus=mechanical_modulus,
            barrier_function=min(1.0, barrier_function),
            vascular_density=10.0,  # Default density
            innervation_density=5.0  # Default density
        )
        
    def _calculate_cellular_specifications(self, tissue_state: TissueState) -> List[CellularState]:
        """Calculate cellular specifications for tissue requirements"""
        specifications = []
        
        # Determine required cellular properties based on tissue needs
        if tissue_state.component == TissueComponent.EPIDERMIS:
            # Epidermal tissue requires keratinocytes
            keratinocyte_spec = CellularState(
                component=CellularComponent.KERATINOCYTE,
                cell_density=tissue_state.thickness / 10.0,  # Approximate conversion
                proliferation_rate=0.1,
                differentiation_state=tissue_state.barrier_function,
                metabolic_activity=0.5,
                signaling_molecules={},
                mechanical_properties={}
            )
            specifications.append(keratinocyte_spec)
            
        elif tissue_state.component == TissueComponent.DERMIS:
            # Dermal tissue requires fibroblasts
            fibroblast_spec = CellularState(
                component=CellularComponent.FIBROBLAST,
                cell_density=tissue_state.thickness / 50.0,  # Approximate conversion
                proliferation_rate=0.05,
                differentiation_state=0.8,
                metabolic_activity=tissue_state.mechanical_modulus / 1e6,
                signaling_molecules={},
                mechanical_properties={}
            )
            specifications.append(fibroblast_spec)
            
        return specifications

class MultiscaleMapper:
    """
    Complete multiscale mapping system
    
    Integrates all scale mappings to provide bidirectional translation
    between molecular, cellular, and tissue scales.
    """
    
    def __init__(self):
        self.mapper_id = str(uuid.uuid4())
        
        # Scale mapping components
        self.mol_to_cell = MolecularToCellularMapping()
        self.cell_to_tissue = CellularToTissueMapping()
        
        # Mapping history for learning and optimization
        self.mapping_history: List[Dict[str, Any]] = []
        
    def full_upscale(self, molecular_states: List[MolecularState]) -> Tuple[List[CellularState], List[TissueState]]:
        """Complete upscaling from molecular to tissue scale"""
        
        # Molecular to cellular
        cellular_states = self.mol_to_cell.upscale(molecular_states)
        
        # Cellular to tissue
        tissue_states = self.cell_to_tissue.upscale(cellular_states)
        
        # Record mapping
        self._record_mapping("full_upscale", {
            'input_molecular': len(molecular_states),
            'output_cellular': len(cellular_states),
            'output_tissue': len(tissue_states)
        })
        
        return cellular_states, tissue_states
        
    def full_downscale(self, tissue_states: List[TissueState]) -> Tuple[List[CellularState], List[MolecularState]]:
        """Complete downscaling from tissue to molecular scale"""
        
        # Tissue to cellular
        cellular_states = self.cell_to_tissue.downscale(tissue_states)
        
        # Cellular to molecular
        molecular_states = self.mol_to_cell.downscale(cellular_states)
        
        # Record mapping
        self._record_mapping("full_downscale", {
            'input_tissue': len(tissue_states),
            'output_cellular': len(cellular_states),
            'output_molecular': len(molecular_states)
        })
        
        return cellular_states, molecular_states
        
    def bidirectional_consistency_check(self, molecular_states: List[MolecularState]) -> Dict[str, float]:
        """Check consistency of bidirectional mappings"""
        
        # Upscale then downscale
        cellular_up, tissue_up = self.full_upscale(molecular_states)
        cellular_down, molecular_down = self.full_downscale(tissue_up)
        
        # Calculate consistency metrics
        consistency_metrics = {
            'molecular_consistency': self._calculate_state_similarity(molecular_states, molecular_down),
            'cellular_consistency': self._calculate_state_similarity(cellular_up, cellular_down),
            'mapping_efficiency': len(molecular_down) / len(molecular_states)
        }
        
        return consistency_metrics
        
    def _calculate_state_similarity(self, states1: List[Any], states2: List[Any]) -> float:
        """Calculate similarity between two state lists"""
        if len(states1) != len(states2):
            return 0.0
            
        similarities = []
        for s1, s2 in zip(states1, states2):
            # Convert to tensor representations and calculate similarity
            tensor1 = s1.to_tensor_representation()
            tensor2 = s2.to_tensor_representation()
            
            # Cosine similarity
            similarity = jnp.dot(tensor1, tensor2) / (jnp.linalg.norm(tensor1) * jnp.linalg.norm(tensor2))
            similarities.append(float(similarity))
            
        return np.mean(similarities)
        
    def _record_mapping(self, mapping_type: str, metrics: Dict[str, Any]):
        """Record mapping operation for analysis"""
        record = {
            'timestamp': jax.numpy.array([0.0]),  # Placeholder timestamp
            'mapping_type': mapping_type,
            'metrics': metrics,
            'mapper_id': self.mapper_id
        }
        self.mapping_history.append(record)
        
    def get_mapping_statistics(self) -> Dict[str, Any]:
        """Get statistics about mapping operations"""
        if not self.mapping_history:
            return {}
            
        upscale_ops = [r for r in self.mapping_history if r['mapping_type'] == 'full_upscale']
        downscale_ops = [r for r in self.mapping_history if r['mapping_type'] == 'full_downscale']
        
        return {
            'total_operations': len(self.mapping_history),
            'upscale_operations': len(upscale_ops),
            'downscale_operations': len(downscale_ops),
            'mapper_id': self.mapper_id
        }

def create_example_molecular_states() -> List[MolecularState]:
    """Create example molecular states for testing"""
    states = []
    
    components = [
        (MolecularComponent.CERAMIDE, 0.1, 0.8, 1e-8),
        (MolecularComponent.CHOLESTEROL, 0.05, 0.6, 1e-9),
        (MolecularComponent.WATER, 0.8, 0.9, 1e-5),
        (MolecularComponent.PROTEIN, 0.2, 0.7, 1e-7)
    ]
    
    for component, conc, activity, mobility in components:
        state = MolecularState(
            component=component,
            concentration=conc,
            activity=activity,
            mobility=mobility,
            binding_affinity={},
            spatial_distribution=jnp.ones(3)
        )
        states.append(state)
        
    return states

