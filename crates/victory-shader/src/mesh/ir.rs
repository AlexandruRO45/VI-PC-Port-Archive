//! Mesh shader IR types used during lowering.

/// A mesh shader program in intermediate representation.
#[derive(Debug, Clone)]
pub(crate) struct Program {
    pub(crate) inputs: Vec<Input>,
    pub(crate) outputs: Vec<Output>,
    pub(crate) blocks: Vec<Block>,
}

/// An input to a mesh shader (per-vertex or per-primitive).
#[derive(Debug, Clone)]
pub(crate) struct Input {
    pub(crate) name: String,
    pub(crate) location: u32,
    pub(crate) format: InputFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputFormat {
    R32G32B32A32Float,
    R32G32B32Float,
    R32G32Float,
    R32Float,
}

/// An output exported by a mesh shader.
#[derive(Debug, Clone)]
pub(crate) struct Output {
    pub(crate) name: String,
    pub(crate) location: u32,
    pub(crate) format: OutputFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    R32G32B32A32Float,
    R32G32B32Float,
}

/// A basic block in the mesh shader IR.
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub(crate) id: u32,
    pub(crate) instructions: Vec<Instruction>,
    pub(crate) terminator: Terminator,
}

#[derive(Debug, Clone)]
pub(crate) enum Instruction {
    // Placeholder for real IR instructions.
    Nop,
}

#[derive(Debug, Clone)]
pub(crate) enum Terminator {
    Return,
    Branch { target: u32 },
    CondBranch { cond: u32, target: u32, else_target: u32 },
}
