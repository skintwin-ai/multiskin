import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { 
  Code, 
  Github, 
  Download, 
  ExternalLink, 
  FileText, 
  Folder,
  Star,
  GitBranch,
  Users,
  Clock,
  Copy,
  Check,
  Terminal,
  Package,
  Zap,
  Brain,
  Layers
} from 'lucide-react';

// File Tree Component
const FileTree = () => {
  const [expandedFolders, setExpandedFolders] = useState(new Set(['src', 'docs', 'tests']));

  const toggleFolder = (folder) => {
    const newExpanded = new Set(expandedFolders);
    if (newExpanded.has(folder)) {
      newExpanded.delete(folder);
    } else {
      newExpanded.add(folder);
    }
    setExpandedFolders(newExpanded);
  };

  const fileStructure = [
    { name: 'src', type: 'folder', children: [
      { name: 'main_integration.py', type: 'file', description: 'Main system integration' },
      { name: 'tensor_field.py', type: 'file', description: 'Tensor field modeling' },
      { name: 'gradient_dynamics.py', type: 'file', description: 'Gradient field dynamics' },
      { name: 'cross_scale_coupling.py', type: 'file', description: 'Cross-scale operators' },
      { name: 'atomspace_bridge.py', type: 'file', description: 'OpenCog integration' },
      { name: 'cognitive_agents.py', type: 'file', description: 'AI agent system' },
      { name: 'scale_mappings.py', type: 'file', description: 'Scale transformation' }
    ]},
    { name: 'docs', type: 'folder', children: [
      { name: 'integration-architecture.md', type: 'file', description: 'System architecture' },
      { name: 'comprehensive-documentation.md', type: 'file', description: 'Full documentation' },
      { name: 'validation-report.md', type: 'file', description: 'Testing results' }
    ]},
    { name: 'tests', type: 'folder', children: [
      { name: 'test_integration.py', type: 'file', description: 'Integration tests' },
      { name: 'test_tensor_field.py', type: 'file', description: 'Tensor field tests' },
      { name: 'test_agents.py', type: 'file', description: 'Agent system tests' }
    ]},
    { name: 'visualization', type: 'folder', children: [
      { name: 'system_architecture.png', type: 'file', description: 'Architecture diagram' },
      { name: 'cognitive_agents_interaction.png', type: 'file', description: 'Agent interactions' },
      { name: 'tensor_field_dynamics.png', type: 'file', description: 'Field dynamics' }
    ]},
    { name: 'requirements.txt', type: 'file', description: 'Python dependencies' },
    { name: 'README.md', type: 'file', description: 'Project overview' },
    { name: 'PROJECT_SUMMARY.md', type: 'file', description: 'Implementation summary' }
  ];

  const renderFileTree = (items, level = 0) => {
    return items.map((item, index) => (
      <div key={index} style={{ marginLeft: `${level * 20}px` }}>
        {item.type === 'folder' ? (
          <div>
            <button
              onClick={() => toggleFolder(item.name)}
              className="flex items-center space-x-2 py-1 hover:bg-muted/50 rounded px-2 w-full text-left"
            >
              <Folder className="w-4 h-4 text-blue-600" />
              <span className="font-medium">{item.name}</span>
            </button>
            {expandedFolders.has(item.name) && item.children && (
              <div className="mt-1">
                {renderFileTree(item.children, level + 1)}
              </div>
            )}
          </div>
        ) : (
          <div className="flex items-center space-x-2 py-1 px-2 hover:bg-muted/50 rounded">
            <FileText className="w-4 h-4 text-gray-600" />
            <span className="text-sm">{item.name}</span>
            {item.description && (
              <span className="text-xs text-muted-foreground ml-auto">{item.description}</span>
            )}
          </div>
        )}
      </div>
    ));
  };

  return (
    <div className="bg-card rounded-lg border border-border p-4">
      <h3 className="font-semibold mb-4 flex items-center space-x-2">
        <Folder className="w-5 h-5" />
        <span>Project Structure</span>
      </h3>
      <div className="font-mono text-sm">
        {renderFileTree(fileStructure)}
      </div>
    </div>
  );
};

// Code Snippet Component
const CodeSnippet = ({ title, language, code, description }) => {
  const [copied, setCopied] = useState(false);

  const copyToClipboard = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="bg-card rounded-lg border border-border p-6">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold">{title}</h3>
        <button
          onClick={copyToClipboard}
          className="flex items-center space-x-1 text-sm text-muted-foreground hover:text-foreground transition-colors"
        >
          {copied ? <Check className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
          <span>{copied ? 'Copied!' : 'Copy'}</span>
        </button>
      </div>
      
      {description && (
        <p className="text-muted-foreground text-sm mb-4">{description}</p>
      )}
      
      <div className="bg-black rounded-lg p-4 overflow-x-auto">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm text-gray-400">{language}</span>
        </div>
        <pre className="text-green-400 text-sm">
          <code>{code}</code>
        </pre>
      </div>
    </div>
  );
};

// Repository Stats Component
const RepositoryStats = () => {
  const stats = [
    { icon: Star, label: 'Stars', value: '127', color: 'text-yellow-600' },
    { icon: GitBranch, label: 'Forks', value: '23', color: 'text-blue-600' },
    { icon: Users, label: 'Contributors', value: '8', color: 'text-green-600' },
    { icon: Clock, label: 'Last Updated', value: '2 hours ago', color: 'text-purple-600' }
  ];

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
      {stats.map((stat, index) => {
        const Icon = stat.icon;
        return (
          <div key={index} className="bg-card rounded-lg border border-border p-4 text-center">
            <Icon className={`w-6 h-6 mx-auto mb-2 ${stat.color}`} />
            <div className="text-2xl font-bold">{stat.value}</div>
            <div className="text-sm text-muted-foreground">{stat.label}</div>
          </div>
        );
      })}
    </div>
  );
};

// Main Source Code Page Component
const SourceCodePage = () => {
  const codeExamples = [
    {
      title: 'System Initialization',
      language: 'python',
      description: 'Initialize the multiscale skin system with OpenCog integration',
      code: `from src.main_integration import create_multiscale_skin_system

# Create and configure the system
system = create_multiscale_skin_system()

# Start the cognitive agents
system.start_system()

# Run simulation
for step in range(100):
    result = system.simulate_step(dt=0.01)
    print(f"Step {step}: {result['patterns_detected']} patterns detected")`
    },
    {
      title: 'Tensor Field Analysis',
      language: 'python',
      description: 'Analyze tensor fields across different biological scales',
      code: `from src.tensor_field import TensorFieldModel, ScaleLevel
import jax.numpy as jnp

# Initialize tensor field model
model = TensorFieldModel()

# Create pH field at tissue scale
ph_field = model.create_field(
    scale=ScaleLevel.TISSUE,
    field_type="ph",
    initial_values=jnp.linspace(5.5, 7.4, 100)
)

# Compute gradients
gradient = model.compute_gradient(ph_field)
print(f"pH gradient magnitude: {gradient.magnitude}")`
    },
    {
      title: 'Cognitive Agent Interaction',
      language: 'python',
      description: 'Coordinate between Deep Tree Echo, Marduk, and CEO agents',
      code: `from src.cognitive_agents import CognitiveAgentSystem, AgentType

# Initialize agent system
agents = CognitiveAgentSystem()

# Deep Tree Echo explores novelty
novelty_insights = agents.get_agent_insights(AgentType.DEEP_TREE_ECHO)

# Marduk provides structured analysis
structural_analysis = agents.get_agent_insights(AgentType.MARDUK)

# CEO coordinates the response
coordination = agents.coordinate_agents(novelty_insights, structural_analysis)
print(f"Coordinated response: {coordination}")`
    },
    {
      title: 'Cross-Scale Coupling',
      language: 'python',
      description: 'Implement coupling between molecular and cellular scales',
      code: `from src.cross_scale_coupling import CrossScaleCouplingOperator
from src.scale_mappings import ScaleMapper

# Create coupling operator
coupling = CrossScaleCouplingOperator()

# Map molecular lipid concentration to cellular membrane properties
molecular_field = get_lipid_concentration_field()
cellular_response = coupling.couple_scales(
    source_field=molecular_field,
    source_scale=ScaleLevel.MOLECULAR,
    target_scale=ScaleLevel.CELLULAR,
    coupling_strength=0.8
)

print(f"Cellular response: {cellular_response}")`
    }
  ];

  return (
    <div className="pt-20 min-h-screen">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <h1 className="text-4xl md:text-5xl font-bold mb-6 text-center">
            <span className="bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">Source Code</span>
          </h1>
          
          <p className="text-xl text-muted-foreground text-center mb-12 max-w-3xl mx-auto">
            Explore the complete implementation of the multiscale skin model with OpenCog integration
          </p>

          {/* Repository Stats */}
          <RepositoryStats />

          {/* Quick Actions */}
          <div className="flex flex-col sm:flex-row gap-4 justify-center my-12">
            <a
              href="https://github.com/your-org/multiscale-skin-opencog"
              className="flex items-center space-x-2 bg-black text-white px-6 py-3 rounded-lg hover:bg-gray-800 transition-colors"
            >
              <Github className="w-5 h-5" />
              <span>View on GitHub</span>
              <ExternalLink className="w-4 h-4" />
            </a>
            
            <button className="flex items-center space-x-2 bg-primary text-primary-foreground px-6 py-3 rounded-lg hover:bg-primary/90 transition-colors">
              <Download className="w-5 h-5" />
              <span>Download ZIP</span>
            </button>
            
            <button className="flex items-center space-x-2 border border-border px-6 py-3 rounded-lg hover:bg-muted/50 transition-colors">
              <Terminal className="w-5 h-5" />
              <span>Clone Repository</span>
            </button>
          </div>

          {/* Main Content Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 mb-12">
            {/* File Tree */}
            <div className="lg:col-span-1">
              <FileTree />
            </div>

            {/* Key Features */}
            <div className="lg:col-span-2 space-y-6">
              <div className="bg-card rounded-lg border border-border p-6">
                <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
                  <Zap className="w-5 h-5" />
                  <span>Key Implementation Features</span>
                </h3>
                
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="flex items-start space-x-3">
                    <Brain className="w-6 h-6 text-blue-600 mt-1" />
                    <div>
                      <h4 className="font-semibold">Cognitive Architecture</h4>
                      <p className="text-sm text-muted-foreground">
                        Distributed AI agents with specialized roles for biological analysis
                      </p>
                    </div>
                  </div>
                  
                  <div className="flex items-start space-x-3">
                    <Layers className="w-6 h-6 text-green-600 mt-1" />
                    <div>
                      <h4 className="font-semibold">Multiscale Modeling</h4>
                      <p className="text-sm text-muted-foreground">
                        Tensor fields spanning molecular to organ scales
                      </p>
                    </div>
                  </div>
                  
                  <div className="flex items-start space-x-3">
                    <Package className="w-6 h-6 text-purple-600 mt-1" />
                    <div>
                      <h4 className="font-semibold">JAX Integration</h4>
                      <p className="text-sm text-muted-foreground">
                        High-performance neural computation with auto-differentiation
                      </p>
                    </div>
                  </div>
                  
                  <div className="flex items-start space-x-3">
                    <Code className="w-6 h-6 text-orange-600 mt-1" />
                    <div>
                      <h4 className="font-semibold">OpenCog Bridge</h4>
                      <p className="text-sm text-muted-foreground">
                        Seamless integration with atomspace and cognitive patterns
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Technology Stack */}
              <div className="bg-card rounded-lg border border-border p-6">
                <h3 className="text-xl font-semibold mb-4">Technology Stack</h3>
                
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {[
                    { name: 'Python', version: '3.11+', color: 'bg-blue-100 text-blue-800' },
                    { name: 'JAX', version: '0.6.2', color: 'bg-green-100 text-green-800' },
                    { name: 'NumPy', version: '2.3.1', color: 'bg-purple-100 text-purple-800' },
                    { name: 'SciPy', version: '1.16.0', color: 'bg-orange-100 text-orange-800' },
                    { name: 'Flask', version: '3.1.1', color: 'bg-red-100 text-red-800' },
                    { name: 'React', version: '19.1.0', color: 'bg-cyan-100 text-cyan-800' },
                    { name: 'OpenCog', version: 'Latest', color: 'bg-indigo-100 text-indigo-800' },
                    { name: 'D3.js', version: '7.9.0', color: 'bg-yellow-100 text-yellow-800' }
                  ].map((tech, index) => (
                    <div key={index} className="text-center">
                      <div className={`inline-block px-3 py-1 rounded-full text-xs font-medium ${tech.color}`}>
                        {tech.name}
                      </div>
                      <div className="text-xs text-muted-foreground mt-1">{tech.version}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Code Examples */}
          <div className="space-y-8">
            <h2 className="text-3xl font-bold text-center mb-8">Code Examples</h2>
            
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {codeExamples.map((example, index) => (
                <CodeSnippet
                  key={index}
                  title={example.title}
                  language={example.language}
                  code={example.code}
                  description={example.description}
                />
              ))}
            </div>
          </div>

          {/* Installation Instructions */}
          <div className="mt-12 bg-card rounded-xl border border-border p-6">
            <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
              <Terminal className="w-5 h-5" />
              <span>Quick Start</span>
            </h3>
            
            <div className="bg-black rounded-lg p-4">
              <pre className="text-green-400 text-sm">
                <code>{`# Clone the repository
git clone https://github.com/your-org/multiscale-skin-opencog.git
cd multiscale-skin-opencog

# Install dependencies
pip install -r requirements.txt

# Run the system
python src/main_integration.py`}</code>
              </pre>
            </div>
          </div>

          {/* Contributing */}
          <div className="mt-8 bg-card rounded-xl border border-border p-6">
            <h3 className="text-xl font-semibold mb-4">Contributing</h3>
            <p className="text-muted-foreground mb-4">
              We welcome contributions to the multiscale skin model project! Please read our contributing guidelines 
              and submit pull requests for any improvements.
            </p>
            
            <div className="flex space-x-4">
              <a
                href="#"
                className="flex items-center space-x-2 text-primary hover:underline"
              >
                <FileText className="w-4 h-4" />
                <span>Contributing Guidelines</span>
              </a>
              
              <a
                href="#"
                className="flex items-center space-x-2 text-primary hover:underline"
              >
                <Github className="w-4 h-4" />
                <span>Issues</span>
              </a>
              
              <a
                href="#"
                className="flex items-center space-x-2 text-primary hover:underline"
              >
                <Users className="w-4 h-4" />
                <span>Discussions</span>
              </a>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
};

export default SourceCodePage;

