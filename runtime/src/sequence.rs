use svod_device::device::Program;
use svod_device::{Error, Result};
use svod_ir::{PhysicalBufferBinding, PhysicalProgramSequence};

struct SequenceChild {
    program: Box<dyn Program>,
    buffers: Vec<PhysicalBufferBinding>,
    variables: Vec<usize>,
    global_size: [usize; 3],
    local_size: Option<[usize; 3]>,
}

/// A target-neutral ordered program chain. Children use the backend's ordinary
/// asynchronous launches, so their existing in-order stream supplies all edges.
pub struct SequenceProgram {
    name: String,
    external_buffers: usize,
    children: Vec<SequenceChild>,
}

impl SequenceProgram {
    pub fn new(
        sequence: &PhysicalProgramSequence,
        programs: Vec<Box<dyn Program>>,
        launches: Vec<([usize; 3], Option<[usize; 3]>)>,
    ) -> Result<Self> {
        if programs.len() != sequence.steps.len() || launches.len() != sequence.steps.len() {
            return Err(Error::Runtime { message: "physical sequence child count changed during compilation".into() });
        }
        let children = sequence
            .steps
            .iter()
            .zip(programs)
            .zip(launches)
            .map(|((step, program), (global_size, local_size))| SequenceChild {
                program,
                buffers: step.buffers.clone(),
                variables: step.variables.clone(),
                global_size,
                local_size,
            })
            .collect();
        Ok(Self { name: "physical_sequence".into(), external_buffers: sequence.globals.len(), children })
    }
}

impl Program for SequenceProgram {
    unsafe fn execute(
        &self,
        buffers: &[*mut u8],
        vals: &[i64],
        _global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        wait: bool,
    ) -> Result<()> {
        let last = self
            .children
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::Runtime { message: "cannot execute an empty physical sequence".into() })?;
        for (index, child) in self.children.iter().enumerate() {
            let mut child_buffers = Vec::with_capacity(child.buffers.len());
            for binding in &child.buffers {
                let position = match binding {
                    PhysicalBufferBinding::External(position) => *position,
                    PhysicalBufferBinding::Temporary { index, .. } => self.external_buffers + index,
                };
                child_buffers.push(*buffers.get(position).ok_or_else(|| Error::Runtime {
                    message: format!("physical sequence child {index} has no buffer at position {position}"),
                })?);
            }
            let child_vals = child
                .variables
                .iter()
                .map(|position| {
                    vals.get(*position).copied().ok_or_else(|| Error::Runtime {
                        message: format!("physical sequence child {index} has no scalar at position {position}"),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            unsafe {
                child.program.execute(
                    &child_buffers,
                    &child_vals,
                    Some(child.global_size),
                    child.local_size,
                    wait && index == last,
                )?;
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }
}
