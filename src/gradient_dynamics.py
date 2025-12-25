"""
Multiscale Skin Model - Gradient Field Dynamics
===============================================

This module implements gradient field dynamics for the multiscale skin model,
including pH gradients, water activity gradients, and lipid concentration
gradients that drive molecular transport and cellular behavior.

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

from tensor_field import TensorField, SpatialCoordinate, GradientField

class GradientType(Enum):
    """Types of gradient fields in skin biology"""
    PH = "pH"
    WATER_ACTIVITY = "water_activity"
    LIPID_CONCENTRATION = "lipid_concentration"
    TEMPERATURE = "temperature"
    MECHANICAL_STRESS = "mechanical_stress"
    IONIC_STRENGTH = "ionic_strength"
    OXYGEN_CONCENTRATION = "oxygen_concentration"

@dataclass
class GradientProperties:
    """Properties of a gradient field"""
    gradient_type: GradientType
    magnitude: float           # Gradient strength
    direction: jnp.ndarray    # Gradient direction (unit vector)
    diffusivity: float        # Diffusion coefficient
    source_term: float        # Source/sink term
    boundary_conditions: Dict[str, float]  # Boundary values
    
    def to_tensor_representation(self) -> jnp.ndarray:
        """Convert to tensor field representation"""
        return jnp.concatenate([
            jnp.array([self.magnitude, self.diffusivity, self.source_term]),
            self.direction
        ])

class GradientDynamics(ABC):
    """Abstract base class for gradient dynamics"""
    
    @abstractmethod
    def compute_flux(self, gradient: jnp.ndarray, properties: GradientProperties) -> jnp.ndarray:
        """Compute flux from gradient"""
        pass
        
    @abstractmethod
    def evolve_gradient(self, current_gradient: jnp.ndarray, dt: float, 
                       properties: GradientProperties) -> jnp.ndarray:
        """Evolve gradient field in time"""
        pass

class pHGradientDynamics(GradientDynamics):
    """
    pH gradient dynamics in skin
    
    Models pH gradients from acidic skin surface (pH ~5.5) to neutral
    deeper layers (pH ~7.4), including buffering effects and transport.
    """
    
    def __init__(self):
        self.dynamics_id = str(uuid.uuid4())
        
        # pH-specific parameters
        self.surface_pH = 5.5
        self.deep_pH = 7.4
        self.buffer_capacity = 0.1  # mol/L/pH unit
        self.proton_mobility = 9.3e-3  # cm²/s/V (high mobility)
        
        # pH-dependent transport coefficients
        self.pH_dependent_permeability = self._create_pH_permeability_function()
        
    def compute_flux(self, gradient: jnp.ndarray, properties: GradientProperties) -> jnp.ndarray:
        """Compute proton flux using modified Fick's law"""
        # Include electrostatic effects and buffering
        effective_diffusivity = self.proton_mobility * (1 + self.buffer_capacity)
        flux = -effective_diffusivity * gradient
        return flux
        
    def evolve_gradient(self, current_gradient: jnp.ndarray, dt: float, 
                       properties: GradientProperties) -> jnp.ndarray:
        """Evolve pH gradient using reaction-diffusion equation"""
        
        # Diffusion term
        diffusion_term = properties.diffusivity * jnp.gradient(jnp.gradient(current_gradient))
        
        # Buffering reaction term
        buffering_term = -self.buffer_capacity * (current_gradient - self.surface_pH)
        
        # Source term (metabolic acid production)
        source_term = properties.source_term
        
        # Update gradient
        gradient_change = dt * (diffusion_term + buffering_term + source_term)
        new_gradient = current_gradient + gradient_change
        
        # Apply boundary conditions
        new_gradient = self._apply_pH_boundary_conditions(new_gradient, properties)
        
        return new_gradient
        
    def _create_pH_permeability_function(self) -> Callable[[float], float]:
        """Create pH-dependent permeability function"""
        def permeability_function(pH: float) -> float:
            # Permeability increases at lower pH (more acidic)
            return 1e-6 * jnp.exp(-(pH - 5.5))
        return permeability_function
        
    def _apply_pH_boundary_conditions(self, gradient: jnp.ndarray, 
                                    properties: GradientProperties) -> jnp.ndarray:
        """Apply pH boundary conditions"""
        # Surface boundary (pH = 5.5)
        gradient = gradient.at[0].set(self.surface_pH)
        
        # Deep boundary (pH = 7.4)
        gradient = gradient.at[-1].set(self.deep_pH)
        
        return gradient
        
    def calculate_pH_dependent_transport(self, pH_field: jnp.ndarray, 
                                       molecule_concentration: jnp.ndarray) -> jnp.ndarray:
        """Calculate pH-dependent molecular transport"""
        transport_rates = jnp.zeros_like(molecule_concentration)
        
        for i, pH in enumerate(pH_field):
            permeability = self.pH_dependent_permeability(pH)
            transport_rates = transport_rates.at[i].set(permeability * molecule_concentration[i])
            
        return transport_rates

class WaterActivityGradientDynamics(GradientDynamics):
    """
    Water activity gradient dynamics in skin
    
    Models water gradients from dry surface to hydrated deeper layers,
    including evaporation, osmotic effects, and barrier function.
    """
    
    def __init__(self):
        self.dynamics_id = str(uuid.uuid4())
        
        # Water activity parameters
        self.surface_water_activity = 0.3  # Dry surface
        self.deep_water_activity = 0.99    # Hydrated deep layers
        self.evaporation_rate = 1e-8       # kg/m²/s
        self.osmotic_coefficient = 0.9
        
        # Humidity-dependent parameters
        self.ambient_humidity = 0.5
        
    def compute_flux(self, gradient: jnp.ndarray, properties: GradientProperties) -> jnp.ndarray:
        """Compute water flux including osmotic effects"""
        # Water flux driven by activity gradient
        osmotic_flux = -properties.diffusivity * self.osmotic_coefficient * gradient
        
        # Evaporation flux at surface
        evaporation_flux = jnp.zeros_like(gradient)
        evaporation_flux = evaporation_flux.at[0].set(-self.evaporation_rate)
        
        total_flux = osmotic_flux + evaporation_flux
        return total_flux
        
    def evolve_gradient(self, current_gradient: jnp.ndarray, dt: float, 
                       properties: GradientProperties) -> jnp.ndarray:
        """Evolve water activity gradient"""
        
        # Diffusion term with osmotic effects
        diffusion_term = properties.diffusivity * self.osmotic_coefficient * \
                        jnp.gradient(jnp.gradient(current_gradient))
        
        # Evaporation term (surface loss)
        evaporation_term = jnp.zeros_like(current_gradient)
        evaporation_term = evaporation_term.at[0].set(-self.evaporation_rate * dt)
        
        # Metabolic water production
        metabolic_term = properties.source_term
        
        # Update gradient
        gradient_change = dt * (diffusion_term + metabolic_term) + evaporation_term
        new_gradient = current_gradient + gradient_change
        
        # Apply boundary conditions
        new_gradient = self._apply_water_boundary_conditions(new_gradient, properties)
        
        return new_gradient
        
    def _apply_water_boundary_conditions(self, gradient: jnp.ndarray, 
                                       properties: GradientProperties) -> jnp.ndarray:
        """Apply water activity boundary conditions"""
        # Surface boundary (depends on ambient humidity)
        surface_activity = self.ambient_humidity * 0.6  # Approximate relationship
        gradient = gradient.at[0].set(surface_activity)
        
        # Deep boundary (high water activity)
        gradient = gradient.at[-1].set(self.deep_water_activity)
        
        # Ensure physical bounds [0, 1]
        gradient = jnp.clip(gradient, 0.0, 1.0)
        
        return gradient
        
    def calculate_barrier_effectiveness(self, water_gradient: jnp.ndarray) -> float:
        """Calculate barrier effectiveness from water gradient"""
        # Steeper gradients indicate better barrier function
        gradient_steepness = jnp.abs(jnp.gradient(water_gradient))
        barrier_effectiveness = jnp.mean(gradient_steepness)
        return float(barrier_effectiveness)

class LipidConcentrationGradientDynamics(GradientDynamics):
    """
    Lipid concentration gradient dynamics in skin
    
    Models lipid gradients in stratum corneum, including ceramide,
    cholesterol, and free fatty acid distributions.
    """
    
    def __init__(self):
        self.dynamics_id = str(uuid.uuid4())
        
        # Lipid composition parameters (molar ratios)
        self.ceramide_ratio = 0.5
        self.cholesterol_ratio = 0.25
        self.fatty_acid_ratio = 0.25
        
        # Phase transition parameters
        self.transition_temperature = 37.0  # °C
        self.lamellar_spacing = 13.4        # nm
        
        # Lipid mobility parameters
        self.lipid_diffusivity = 1e-12      # cm²/s (very slow)
        
    def compute_flux(self, gradient: jnp.ndarray, properties: GradientProperties) -> jnp.ndarray:
        """Compute lipid flux considering phase behavior"""
        # Temperature-dependent diffusivity
        temperature_factor = jnp.exp(-(self.transition_temperature - 37.0) / 10.0)
        effective_diffusivity = self.lipid_diffusivity * temperature_factor
        
        # Lipid flux
        flux = -effective_diffusivity * gradient
        
        return flux
        
    def evolve_gradient(self, current_gradient: jnp.ndarray, dt: float, 
                       properties: GradientProperties) -> jnp.ndarray:
        """Evolve lipid concentration gradient"""
        
        # Diffusion term (very slow for lipids)
        diffusion_term = self.lipid_diffusivity * jnp.gradient(jnp.gradient(current_gradient))
        
        # Lipid synthesis term (keratinocyte production)
        synthesis_term = properties.source_term
        
        # Lipid degradation term
        degradation_term = -0.01 * current_gradient  # First-order degradation
        
        # Phase separation effects
        phase_term = self._calculate_phase_separation_term(current_gradient)
        
        # Update gradient
        gradient_change = dt * (diffusion_term + synthesis_term + degradation_term + phase_term)
        new_gradient = current_gradient + gradient_change
        
        # Apply boundary conditions
        new_gradient = self._apply_lipid_boundary_conditions(new_gradient, properties)
        
        return new_gradient
        
    def _calculate_phase_separation_term(self, concentration: jnp.ndarray) -> jnp.ndarray:
        """Calculate phase separation effects on lipid distribution"""
        # Simplified phase separation model
        # Lipids tend to organize into lamellar structures
        lamellar_preference = jnp.sin(2 * jnp.pi * jnp.arange(len(concentration)) / 10)
        phase_term = 0.001 * lamellar_preference * concentration
        
        return phase_term
        
    def _apply_lipid_boundary_conditions(self, gradient: jnp.ndarray, 
                                       properties: GradientProperties) -> jnp.ndarray:
        """Apply lipid concentration boundary conditions"""
        # Surface boundary (high lipid concentration)
        gradient = gradient.at[0].set(0.8)
        
        # Deep boundary (lower lipid concentration)
        gradient = gradient.at[-1].set(0.1)
        
        # Ensure non-negative concentrations
        gradient = jnp.maximum(gradient, 0.0)
        
        return gradient
        
    def calculate_lamellar_organization(self, lipid_gradient: jnp.ndarray) -> Dict[str, float]:
        """Calculate lamellar organization metrics"""
        # Analyze spatial periodicity
        fft_spectrum = jnp.fft.fft(lipid_gradient)
        dominant_frequency = jnp.argmax(jnp.abs(fft_spectrum))
        
        # Calculate organization metrics
        organization_metrics = {
            'lamellar_spacing': len(lipid_gradient) / max(1, dominant_frequency),
            'organization_strength': float(jnp.max(jnp.abs(fft_spectrum))),
            'gradient_steepness': float(jnp.mean(jnp.abs(jnp.gradient(lipid_gradient))))
        }
        
        return organization_metrics

class CoupledGradientSystem:
    """
    Coupled gradient system for multiscale skin dynamics
    
    Integrates multiple gradient fields and their interactions to model
    the complete gradient-driven dynamics in skin biology.
    """
    
    def __init__(self):
        self.system_id = str(uuid.uuid4())
        
        # Gradient dynamics components
        self.pH_dynamics = pHGradientDynamics()
        self.water_dynamics = WaterActivityGradientDynamics()
        self.lipid_dynamics = LipidConcentrationGradientDynamics()
        
        # Coupling coefficients between gradients
        self.coupling_matrix = jnp.array([
            [1.0, 0.3, 0.2],  # pH coupling
            [0.2, 1.0, 0.4],  # Water coupling
            [0.1, 0.3, 1.0]   # Lipid coupling
        ])
        
        # System state
        self.current_gradients: Dict[GradientType, jnp.ndarray] = {}
        self.gradient_properties: Dict[GradientType, GradientProperties] = {}
        
    def initialize_gradients(self, spatial_points: int = 100):
        """Initialize gradient fields with realistic profiles"""
        z_coords = jnp.linspace(0, 200, spatial_points)  # 0-200 μm depth
        
        # Initialize pH gradient (acidic surface to neutral deep)
        pH_profile = 5.5 + 1.9 * (1 - jnp.exp(-z_coords / 50))
        self.current_gradients[GradientType.PH] = pH_profile
        
        # Initialize water activity gradient (dry surface to hydrated deep)
        water_profile = 0.3 + 0.69 * (1 - jnp.exp(-z_coords / 30))
        self.current_gradients[GradientType.WATER_ACTIVITY] = water_profile
        
        # Initialize lipid concentration gradient (high surface to low deep)
        lipid_profile = 0.8 * jnp.exp(-z_coords / 20) + 0.1
        self.current_gradients[GradientType.LIPID_CONCENTRATION] = lipid_profile
        
        # Initialize gradient properties
        self._initialize_gradient_properties()
        
    def _initialize_gradient_properties(self):
        """Initialize properties for each gradient type"""
        self.gradient_properties[GradientType.PH] = GradientProperties(
            gradient_type=GradientType.PH,
            magnitude=1.0,
            direction=jnp.array([0, 0, 1]),  # Depth direction
            diffusivity=1e-5,
            source_term=0.01,
            boundary_conditions={'surface': 5.5, 'deep': 7.4}
        )
        
        self.gradient_properties[GradientType.WATER_ACTIVITY] = GradientProperties(
            gradient_type=GradientType.WATER_ACTIVITY,
            magnitude=0.7,
            direction=jnp.array([0, 0, 1]),
            diffusivity=1e-6,
            source_term=0.001,
            boundary_conditions={'surface': 0.3, 'deep': 0.99}
        )
        
        self.gradient_properties[GradientType.LIPID_CONCENTRATION] = GradientProperties(
            gradient_type=GradientType.LIPID_CONCENTRATION,
            magnitude=0.8,
            direction=jnp.array([0, 0, -1]),  # Opposite direction
            diffusivity=1e-12,
            source_term=0.005,
            boundary_conditions={'surface': 0.8, 'deep': 0.1}
        )
        
    def evolve_coupled_system(self, dt: float, coupling_strength: float = 0.1) -> Dict[GradientType, jnp.ndarray]:
        """Evolve coupled gradient system"""
        
        # Store current gradients
        old_gradients = self.current_gradients.copy()
        
        # Evolve each gradient independently
        independent_evolution = {}
        
        # pH evolution
        independent_evolution[GradientType.PH] = self.pH_dynamics.evolve_gradient(
            old_gradients[GradientType.PH], dt, 
            self.gradient_properties[GradientType.PH]
        )
        
        # Water evolution
        independent_evolution[GradientType.WATER_ACTIVITY] = self.water_dynamics.evolve_gradient(
            old_gradients[GradientType.WATER_ACTIVITY], dt,
            self.gradient_properties[GradientType.WATER_ACTIVITY]
        )
        
        # Lipid evolution
        independent_evolution[GradientType.LIPID_CONCENTRATION] = self.lipid_dynamics.evolve_gradient(
            old_gradients[GradientType.LIPID_CONCENTRATION], dt,
            self.gradient_properties[GradientType.LIPID_CONCENTRATION]
        )
        
        # Apply coupling effects
        coupled_gradients = self._apply_gradient_coupling(
            independent_evolution, coupling_strength
        )
        
        # Update current gradients
        self.current_gradients = coupled_gradients
        
        return coupled_gradients
        
    def _apply_gradient_coupling(self, independent_gradients: Dict[GradientType, jnp.ndarray], 
                               coupling_strength: float) -> Dict[GradientType, jnp.ndarray]:
        """Apply coupling between gradient fields"""
        
        gradient_types = [GradientType.PH, GradientType.WATER_ACTIVITY, GradientType.LIPID_CONCENTRATION]
        gradient_arrays = [independent_gradients[gt] for gt in gradient_types]
        
        # Stack gradients for matrix operations
        stacked_gradients = jnp.stack(gradient_arrays, axis=0)
        
        # Apply coupling matrix
        coupling_effects = coupling_strength * jnp.dot(self.coupling_matrix, stacked_gradients)
        
        # Combine independent evolution with coupling effects
        coupled_arrays = stacked_gradients + coupling_effects - stacked_gradients
        
        # Convert back to dictionary
        coupled_gradients = {}
        for i, gradient_type in enumerate(gradient_types):
            coupled_gradients[gradient_type] = coupled_arrays[i]
            
        return coupled_gradients
        
    def calculate_transport_coefficients(self) -> Dict[str, jnp.ndarray]:
        """Calculate transport coefficients from current gradients"""
        
        pH_gradient = self.current_gradients[GradientType.PH]
        water_gradient = self.current_gradients[GradientType.WATER_ACTIVITY]
        lipid_gradient = self.current_gradients[GradientType.LIPID_CONCENTRATION]
        
        # pH-dependent permeability
        pH_permeability = 1e-6 * jnp.exp(-(pH_gradient - 5.5))
        
        # Water-dependent diffusivity
        water_diffusivity = 1e-8 * water_gradient**2
        
        # Lipid-dependent barrier effectiveness
        barrier_effectiveness = lipid_gradient * (1 - water_gradient)
        
        return {
            'pH_permeability': pH_permeability,
            'water_diffusivity': water_diffusivity,
            'barrier_effectiveness': barrier_effectiveness
        }
        
    def get_system_state(self) -> Dict[str, Any]:
        """Get current system state for analysis"""
        
        transport_coeffs = self.calculate_transport_coefficients()
        
        return {
            'system_id': self.system_id,
            'gradient_types': list(self.current_gradients.keys()),
            'gradient_shapes': {gt.value: grad.shape for gt, grad in self.current_gradients.items()},
            'transport_coefficients': {k: float(jnp.mean(v)) for k, v in transport_coeffs.items()},
            'coupling_strength': float(jnp.mean(self.coupling_matrix)),
            'barrier_effectiveness': float(jnp.mean(transport_coeffs['barrier_effectiveness']))
        }

def create_example_gradient_system() -> CoupledGradientSystem:
    """Create example coupled gradient system for testing"""
    system = CoupledGradientSystem()
    system.initialize_gradients(spatial_points=50)
    return system

