// Candidate generation, hill climbing algorithm, batch evaluation, and video temporal coherence

pub mod brush_variants;
pub mod canvas_error;
pub mod candidate_generator;
pub mod color_prior;
pub mod grid_search;
pub mod importance;
pub mod motion;
pub mod neural_proposal;
pub mod optical_flow;
pub mod similar_brushes;
pub mod hill_climber;
pub mod scene_cut;
pub mod static_screen;
pub mod video_pipeline;
pub mod visibility;

pub use candidate_generator::CandidateGenerator;
pub use hill_climber::{HillClimber, select_best};
pub use neural_proposal::{NeuralProposalConfig, NeuralProposalModel};
pub use video_pipeline::VideoPipeline;
