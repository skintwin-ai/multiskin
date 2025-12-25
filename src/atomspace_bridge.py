"""
Multiscale Skin Model - OpenCog Atomspace Bridge
===============================================

This module provides the bridge between the multiscale skin model and
OpenCog's atomspace representation, enabling cognitive reasoning about
skin dynamics and emergent phenomena.

Author: Manus AI
Date: July 17, 2025
"""

import numpy as np
import jax.numpy as jnp
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import uuid
import json
from datetime import datetime

# Import skin model components
from tensor_field import TensorField, ScaleLevel, SpatialCoordinate, TemporalCoordinate, ScaleCoordinate
from scale_mappings import MolecularState, CellularState, TissueState, MultiscaleMapper
from gradient_dynamics import CoupledGradientSystem, GradientType
from cross_scale_coupling import MultiscaleCouplingNetwork

class AtomType(Enum):
    """OpenCog atom types for skin model"""
    # Node types
    CONCEPT_NODE = "ConceptNode"
    PREDICATE_NODE = "PredicateNode"
    SPATIAL_NODE = "SpatialNode"
    TEMPORAL_NODE = "TemporalNode"
    SCALE_NODE = "ScaleNode"
    MOLECULE_NODE = "MoleculeNode"
    CELL_NODE = "CellNode"
    TISSUE_NODE = "TissueNode"
    ORGAN_NODE = "OrganNode"
    GRADIENT_FIELD_NODE = "GradientFieldNode"
    PATTERN_NODE = "PatternNode"
    
    # Link types
    EVALUATION_LINK = "EvaluationLink"
    INHERITANCE_LINK = "InheritanceLink"
    SIMILARITY_LINK = "SimilarityLink"
    IMPLICATION_LINK = "ImplicationLink"
    LIST_LINK = "ListLink"
    TENSOR_LINK = "TensorLink"
    GRADIENT_LINK = "GradientLink"
    COUPLING_LINK = "CouplingLink"
    PROCESS_LINK = "ProcessLink"
    EMERGENT_LINK = "EmergentLink"

@dataclass
class AtomspaceAtom:
    """Representation of an atomspace atom"""
    atom_type: AtomType
    name: str
    uuid: str
    truth_value: Tuple[float, float]  # (strength, confidence)
    attention_value: float
    values: Dict[str, Any]  # Associated values
    outgoing_set: List[str]  # UUIDs of outgoing atoms
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            'atom_type': self.atom_type.value,
            'name': self.name,
            'uuid': self.uuid,
            'truth_value': self.truth_value,
            'attention_value': self.attention_value,
            'values': self.values,
            'outgoing_set': self.outgoing_set
        }

class SkinModelAtomspace:
    """
    Atomspace representation for the multiscale skin model
    
    Provides the bridge between skin model components and OpenCog's
    atomspace hypergraph representation.
    """
    
    def __init__(self, atomspace_id: str = None):
        self.atomspace_id = atomspace_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        
        # Atomspace storage
        self.atoms: Dict[str, AtomspaceAtom] = {}
        self.atom_index: Dict[str, List[str]] = {}  # Index by atom type
        
        # Skin model components
        self.tensor_field: Optional[TensorField] = None
        self.multiscale_mapper: Optional[MultiscaleMapper] = None
        self.gradient_system: Optional[CoupledGradientSystem] = None
        self.coupling_network: Optional[MultiscaleCouplingNetwork] = None
        
        # Pattern recognition state
        self.detected_patterns: Dict[str, Dict[str, Any]] = {}
        self.emergent_phenomena: Dict[str, Dict[str, Any]] = {}
        
        # Initialize base atomspace structure
        self._initialize_base_structure()
        
    def _initialize_base_structure(self):
        """Initialize base atomspace structure for skin model"""
        
        # Create scale hierarchy nodes
        for scale in ScaleLevel:
            scale_atom = AtomspaceAtom(
                atom_type=AtomType.SCALE_NODE,
                name=scale.value,
                uuid=str(uuid.uuid4()),
                truth_value=(1.0, 1.0),
                attention_value=0.5,
                values={'scale_level': scale.value},
                outgoing_set=[]
            )
            self._add_atom(scale_atom)
            
        # Create gradient field type nodes
        for gradient_type in GradientType:
            gradient_atom = AtomspaceAtom(
                atom_type=AtomType.GRADIENT_FIELD_NODE,
                name=gradient_type.value,
                uuid=str(uuid.uuid4()),
                truth_value=(1.0, 1.0),
                attention_value=0.5,
                values={'gradient_type': gradient_type.value},
                outgoing_set=[]
            )
            self._add_atom(gradient_atom)
            
        # Create base concepts
        base_concepts = [
            "skin_barrier_function",
            "molecular_transport",
            "cellular_differentiation",
            "tissue_organization",
            "homeostatic_regulation",
            "emergent_behavior",
            "multiscale_coupling"
        ]
        
        for concept in base_concepts:
            concept_atom = AtomspaceAtom(
                atom_type=AtomType.CONCEPT_NODE,
                name=concept,
                uuid=str(uuid.uuid4()),
                truth_value=(0.8, 0.9),
                attention_value=0.6,
                values={},
                outgoing_set=[]
            )
            self._add_atom(concept_atom)
            
    def _add_atom(self, atom: AtomspaceAtom):
        """Add atom to atomspace"""
        self.atoms[atom.uuid] = atom
        
        # Update index
        atom_type_key = atom.atom_type.value
        if atom_type_key not in self.atom_index:
            self.atom_index[atom_type_key] = []
        self.atom_index[atom_type_key].append(atom.uuid)
        
    def integrate_tensor_field(self, tensor_field: TensorField):
        """Integrate tensor field into atomspace"""
        self.tensor_field = tensor_field
        
        # Convert spatial coordinates to atoms
        for coord_id, spatial_coord in tensor_field.spatial_field.items():
            spatial_atom = AtomspaceAtom(
                atom_type=AtomType.SPATIAL_NODE,
                name=f"spatial_{coord_id}",
                uuid=str(uuid.uuid4()),
                truth_value=(1.0, 1.0),
                attention_value=0.7,
                values={
                    'x': spatial_coord.x,
                    'y': spatial_coord.y,
                    'z': spatial_coord.z,
                    'scale': spatial_coord.scale.value,
                    'region_id': spatial_coord.region_id
                },
                outgoing_set=[]
            )
            self._add_atom(spatial_atom)
            
        # Convert temporal coordinates to atoms
        for coord_id, temporal_coord in tensor_field.temporal_field.items():
            temporal_atom = AtomspaceAtom(
                atom_type=AtomType.TEMPORAL_NODE,
                name=f"temporal_{coord_id}",
                uuid=str(uuid.uuid4()),
                truth_value=(1.0, 1.0),
                attention_value=0.7,
                values={
                    'time': temporal_coord.time,
                    'frequency': temporal_coord.frequency,
                    'phase': temporal_coord.phase,
                    'scale': temporal_coord.scale.value
                },
                outgoing_set=[]
            )
            self._add_atom(temporal_atom)
            
        # Convert field values to tensor links
        for (spatial_id, temporal_id, scale_id), field_value in tensor_field.field_values.items():
            tensor_link = AtomspaceAtom(
                atom_type=AtomType.TENSOR_LINK,
                name=f"tensor_{spatial_id}_{temporal_id}_{scale_id}",
                uuid=str(uuid.uuid4()),
                truth_value=(0.9, 0.8),
                attention_value=0.8,
                values={
                    'field_value': field_value.tolist(),
                    'spatial_id': spatial_id,
                    'temporal_id': temporal_id,
                    'scale_id': scale_id
                },
                outgoing_set=[]
            )
            self._add_atom(tensor_link)
            
    def integrate_scale_mappings(self, multiscale_mapper: MultiscaleMapper):
        """Integrate scale mappings into atomspace"""
        self.multiscale_mapper = multiscale_mapper
        
        # Create mapping relationship atoms
        mapping_types = [
            ("molecular_to_cellular", "upscaling"),
            ("cellular_to_tissue", "upscaling"),
            ("cellular_to_molecular", "downscaling"),
            ("tissue_to_cellular", "downscaling")
        ]
        
        for mapping_name, direction in mapping_types:
            mapping_atom = AtomspaceAtom(
                atom_type=AtomType.PROCESS_LINK,
                name=mapping_name,
                uuid=str(uuid.uuid4()),
                truth_value=(0.8, 0.9),
                attention_value=0.7,
                values={
                    'mapping_direction': direction,
                    'mapper_id': multiscale_mapper.mapper_id
                },
                outgoing_set=[]
            )
            self._add_atom(mapping_atom)
            
    def integrate_gradient_system(self, gradient_system: CoupledGradientSystem):
        """Integrate gradient system into atomspace"""
        self.gradient_system = gradient_system
        
        # Convert gradient fields to atoms
        for gradient_type, gradient_field in gradient_system.current_gradients.items():
            gradient_atom = AtomspaceAtom(
                atom_type=AtomType.GRADIENT_FIELD_NODE,
                name=f"gradient_{gradient_type.value}",
                uuid=str(uuid.uuid4()),
                truth_value=(0.9, 0.8),
                attention_value=0.8,
                values={
                    'gradient_type': gradient_type.value,
                    'field_data': gradient_field.tolist(),
                    'system_id': gradient_system.system_id
                },
                outgoing_set=[]
            )
            self._add_atom(gradient_atom)
            
        # Create gradient coupling links
        coupling_pairs = [
            (GradientType.PH, GradientType.WATER_ACTIVITY),
            (GradientType.WATER_ACTIVITY, GradientType.LIPID_CONCENTRATION),
            (GradientType.PH, GradientType.LIPID_CONCENTRATION)
        ]
        
        for grad1, grad2 in coupling_pairs:
            coupling_link = AtomspaceAtom(
                atom_type=AtomType.COUPLING_LINK,
                name=f"gradient_coupling_{grad1.value}_{grad2.value}",
                uuid=str(uuid.uuid4()),
                truth_value=(0.7, 0.8),
                attention_value=0.6,
                values={
                    'source_gradient': grad1.value,
                    'target_gradient': grad2.value,
                    'coupling_strength': 0.3
                },
                outgoing_set=[]
            )
            self._add_atom(coupling_link)
            
    def integrate_coupling_network(self, coupling_network: MultiscaleCouplingNetwork):
        """Integrate coupling network into atomspace"""
        self.coupling_network = coupling_network
        
        # Convert scale couplings to atoms
        coupling_types = [
            ("molecular_to_cellular", ScaleLevel.MOLECULAR, ScaleLevel.CELLULAR),
            ("cellular_to_tissue", ScaleLevel.CELLULAR, ScaleLevel.TISSUE),
            ("tissue_to_organ", ScaleLevel.TISSUE, ScaleLevel.ORGAN)
        ]
        
        for coupling_name, source_scale, target_scale in coupling_types:
            coupling_atom = AtomspaceAtom(
                atom_type=AtomType.COUPLING_LINK,
                name=coupling_name,
                uuid=str(uuid.uuid4()),
                truth_value=(0.8, 0.9),
                attention_value=0.7,
                values={
                    'source_scale': source_scale.value,
                    'target_scale': target_scale.value,
                    'network_id': coupling_network.network_id
                },
                outgoing_set=[]
            )
            self._add_atom(coupling_atom)
            
    def detect_emergent_patterns(self, similarity_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Detect emergent patterns in atomspace"""
        detected_patterns = []
        
        # Get all tensor links for pattern analysis
        tensor_links = self.get_atoms_by_type(AtomType.TENSOR_LINK)
        
        # Compare tensor links for structural similarity
        for i, link1_uuid in enumerate(tensor_links):
            for j, link2_uuid in enumerate(tensor_links[i+1:], i+1):
                link1 = self.atoms[link1_uuid]
                link2 = self.atoms[link2_uuid]
                
                # Calculate similarity based on field values
                similarity = self._calculate_tensor_similarity(link1, link2)
                
                if similarity > similarity_threshold:
                    pattern_id = str(uuid.uuid4())
                    pattern_info = {
                        'pattern_id': pattern_id,
                        'similarity': similarity,
                        'atoms': [link1_uuid, link2_uuid],
                        'pattern_type': 'tensor_similarity',
                        'detection_time': datetime.now().isoformat()
                    }
                    
                    detected_patterns.append(pattern_info)
                    self.detected_patterns[pattern_id] = pattern_info
                    
                    # Create pattern atom
                    pattern_atom = AtomspaceAtom(
                        atom_type=AtomType.PATTERN_NODE,
                        name=f"pattern_{pattern_id}",
                        uuid=str(uuid.uuid4()),
                        truth_value=(similarity, 0.8),
                        attention_value=0.9,
                        values=pattern_info,
                        outgoing_set=[link1_uuid, link2_uuid]
                    )
                    self._add_atom(pattern_atom)
                    
        return detected_patterns
        
    def _calculate_tensor_similarity(self, link1: AtomspaceAtom, link2: AtomspaceAtom) -> float:
        """Calculate similarity between tensor links"""
        try:
            field1 = np.array(link1.values['field_value'])
            field2 = np.array(link2.values['field_value'])
            
            # Ensure same shape
            if field1.shape != field2.shape:
                return 0.0
                
            # Cosine similarity
            dot_product = np.dot(field1.flatten(), field2.flatten())
            norm1 = np.linalg.norm(field1)
            norm2 = np.linalg.norm(field2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except (KeyError, ValueError, TypeError):
            return 0.0
            
    def observe_emergent_phenomena(self, phenomenon_type: str, description: str, 
                                 context_data: Dict[str, Any]) -> str:
        """Observe and document emergent phenomena"""
        phenomenon_id = str(uuid.uuid4())
        
        phenomenon_info = {
            'phenomenon_id': phenomenon_id,
            'phenomenon_type': phenomenon_type,
            'description': description,
            'context_data': context_data,
            'observation_time': datetime.now().isoformat(),
            'significance_score': self._calculate_significance(context_data)
        }
        
        self.emergent_phenomena[phenomenon_id] = phenomenon_info
        
        # Create emergent phenomenon atom
        emergent_atom = AtomspaceAtom(
            atom_type=AtomType.EMERGENT_LINK,
            name=f"emergent_{phenomenon_id}",
            uuid=str(uuid.uuid4()),
            truth_value=(phenomenon_info['significance_score'], 0.8),
            attention_value=0.9,
            values=phenomenon_info,
            outgoing_set=[]
        )
        self._add_atom(emergent_atom)
        
        return phenomenon_id
        
    def _calculate_significance(self, context_data: Dict[str, Any]) -> float:
        """Calculate significance score for emergent phenomena"""
        # Simple significance calculation based on context data
        significance = 0.5  # Base significance
        
        if 'field_changes' in context_data:
            field_changes = context_data['field_changes']
            if isinstance(field_changes, dict):
                significance += 0.3 * min(1.0, sum(field_changes.values()) / 10.0)
                
        if 'coupling_strength' in context_data:
            coupling_strength = context_data['coupling_strength']
            significance += 0.2 * min(1.0, coupling_strength)
            
        return min(1.0, significance)
        
    def get_atoms_by_type(self, atom_type: AtomType) -> List[str]:
        """Get all atoms of specified type"""
        return self.atom_index.get(atom_type.value, [])
        
    def get_atom(self, atom_uuid: str) -> Optional[AtomspaceAtom]:
        """Get atom by UUID"""
        return self.atoms.get(atom_uuid)
        
    def query_patterns(self, pattern_type: str = None) -> List[Dict[str, Any]]:
        """Query detected patterns"""
        if pattern_type is None:
            return list(self.detected_patterns.values())
        else:
            return [p for p in self.detected_patterns.values() 
                   if p.get('pattern_type') == pattern_type]
            
    def query_emergent_phenomena(self, phenomenon_type: str = None) -> List[Dict[str, Any]]:
        """Query emergent phenomena"""
        if phenomenon_type is None:
            return list(self.emergent_phenomena.values())
        else:
            return [p for p in self.emergent_phenomena.values() 
                   if p.get('phenomenon_type') == phenomenon_type]
            
    def get_atomspace_statistics(self) -> Dict[str, Any]:
        """Get atomspace statistics"""
        atom_counts = {}
        for atom_type in AtomType:
            atom_counts[atom_type.value] = len(self.get_atoms_by_type(atom_type))
            
        return {
            'atomspace_id': self.atomspace_id,
            'created_at': self.created_at.isoformat(),
            'total_atoms': len(self.atoms),
            'atom_counts_by_type': atom_counts,
            'detected_patterns': len(self.detected_patterns),
            'emergent_phenomena': len(self.emergent_phenomena),
            'has_tensor_field': self.tensor_field is not None,
            'has_multiscale_mapper': self.multiscale_mapper is not None,
            'has_gradient_system': self.gradient_system is not None,
            'has_coupling_network': self.coupling_network is not None
        }
        
    def export_atomspace(self, filepath: str):
        """Export atomspace to JSON file"""
        export_data = {
            'atomspace_id': self.atomspace_id,
            'created_at': self.created_at.isoformat(),
            'atoms': {uuid: atom.to_dict() for uuid, atom in self.atoms.items()},
            'atom_index': self.atom_index,
            'detected_patterns': self.detected_patterns,
            'emergent_phenomena': self.emergent_phenomena,
            'statistics': self.get_atomspace_statistics()
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
            
    def import_atomspace(self, filepath: str):
        """Import atomspace from JSON file"""
        with open(filepath, 'r') as f:
            import_data = json.load(f)
            
        self.atomspace_id = import_data['atomspace_id']
        self.created_at = datetime.fromisoformat(import_data['created_at'])
        
        # Reconstruct atoms
        self.atoms = {}
        for uuid, atom_dict in import_data['atoms'].items():
            atom = AtomspaceAtom(
                atom_type=AtomType(atom_dict['atom_type']),
                name=atom_dict['name'],
                uuid=atom_dict['uuid'],
                truth_value=tuple(atom_dict['truth_value']),
                attention_value=atom_dict['attention_value'],
                values=atom_dict['values'],
                outgoing_set=atom_dict['outgoing_set']
            )
            self.atoms[uuid] = atom
            
        self.atom_index = import_data['atom_index']
        self.detected_patterns = import_data['detected_patterns']
        self.emergent_phenomena = import_data['emergent_phenomena']

def create_integrated_skin_atomspace() -> SkinModelAtomspace:
    """Create integrated skin model atomspace with all components"""
    from tensor_field import SkinTensorFieldModel
    from scale_mappings import MultiscaleMapper, create_example_molecular_states
    from gradient_dynamics import create_example_gradient_system
    from cross_scale_coupling import create_example_coupling_network
    
    # Create atomspace
    atomspace = SkinModelAtomspace()
    
    # Create and integrate tensor field model
    tensor_model = SkinTensorFieldModel()
    tensor_model.initialize_standard_skin_model()
    atomspace.integrate_tensor_field(tensor_model.tensor_field)
    
    # Create and integrate multiscale mapper
    mapper = MultiscaleMapper()
    atomspace.integrate_scale_mappings(mapper)
    
    # Create and integrate gradient system
    gradient_system = create_example_gradient_system()
    atomspace.integrate_gradient_system(gradient_system)
    
    # Create and integrate coupling network
    coupling_network = create_example_coupling_network()
    atomspace.integrate_coupling_network(coupling_network)
    
    # Detect initial patterns
    patterns = atomspace.detect_emergent_patterns()
    
    # Observe initial emergent phenomena
    atomspace.observe_emergent_phenomena(
        "system_initialization",
        "Complete multiscale skin model integrated into atomspace",
        {
            'tensor_field_size': len(tensor_model.tensor_field.field_values),
            'gradient_fields': len(gradient_system.current_gradients),
            'coupling_operators': len(coupling_network.coupling_history)
        }
    )
    
    return atomspace

