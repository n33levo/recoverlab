use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::sync::mpsc;
use std::time::Instant;

const DT: f32 = 1.0 / 120.0;
const SUBSTEPS: usize = 4;
const ACTION_STEPS: usize = 16;
const ACTIONS: [&str; 6] = ["pull", "peel_left", "peel_right", "probe", "unload", "stop"];

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Scenario {
    length: f32,
    thickness: f32,
    young_modulus: f32,
    tear_strain: f32,
    weakness: [f32; 2],
    force_limit: f32,
    max_steps: usize,
    damage_step: Option<usize>,
    damage_side: usize,
    timestep_divisor: usize,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            length: 0.8,
            thickness: 0.08,
            young_modulus: 1800.0,
            tear_strain: 0.16,
            weakness: [1.0, 1.0],
            force_limit: 12.0,
            max_steps: 24,
            damage_step: None,
            damage_side: 0,
            timestep_divisor: 1,
        }
    }
}

impl Scenario {
    fn validate(&self) -> Result<(), String> {
        for (name, value, low, high) in [
            ("length", self.length, 0.3, 1.5),
            ("thickness", self.thickness, 0.025, 0.2),
            ("young_modulus", self.young_modulus, 100.0, 20000.0),
            ("tear_strain", self.tear_strain, 0.02, 0.8),
            ("force_limit", self.force_limit, 0.01, 1000.0),
            ("weakness[0]", self.weakness[0], 0.1, 2.0),
            ("weakness[1]", self.weakness[1], 0.1, 2.0),
        ] {
            if !value.is_finite() || !(low..=high).contains(&value) {
                return Err(format!(
                    "{name} must be finite and between {low} and {high}"
                ));
            }
        }
        if self.max_steps == 0 || self.max_steps > 100 || self.damage_side > 1 {
            return Err("invalid max_steps or damage_side".into());
        }
        if ![1, 2, 4].contains(&self.timestep_divisor) {
            return Err("timestep_divisor must be 1, 2, or 4".into());
        }
        if self
            .damage_step
            .is_some_and(|s| s == 0 || s > self.max_steps)
        {
            return Err("damage_step must be within the episode".into());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Environment {
    world: PhysicsWorld,
    scenario: Scenario,
    payload: RigidBodyHandle,
    gripper: RigidBodyHandle,
    anchors: [RigidBodyHandle; 2],
    position: [f32; 3],
    angle: f32,
    step: usize,
    physics_steps: usize,
    torn_cells: usize,
    force: f32,
    max_force: f32,
    done: bool,
    outcome: String,
    initial_mass: f32,
}

impl Environment {
    fn evaluate_shared(&self, actions: Vec<Vec<String>>) -> Result<Value, String> {
        if self.done {
            return Err("episode is terminal; reset before evaluating".into());
        }
        if actions.is_empty()
            || actions.len() > 11
            || actions.iter().any(|seq| seq.is_empty() || seq.len() > 4)
        {
            return Err("evaluate_shared accepts 1..11 sequences of 1..4 actions".into());
        }
        if actions
            .iter()
            .flatten()
            .any(|a| !ACTIONS.contains(&a.as_str()))
        {
            return Err("unknown candidate action".into());
        }
        let started = Instant::now();
        let mut root = self.fork();
        root.scenario.damage_step = None;
        // Request-local prefixes cannot outlive a real action or external intervention.
        let mut prefixes = BTreeMap::from([(Vec::<String>::new(), (root, Vec::<Value>::new()))]);
        let mut computed_steps = 0_u64;
        let mut cache_hits = 0;
        let mut candidates = Vec::new();
        for sequence in actions {
            let mut prefix = Vec::new();
            for action in &sequence {
                let (parent, history) = &prefixes[&prefix];
                if parent.done {
                    break;
                }
                let mut child_key = prefix.clone();
                child_key.push(action.clone());
                if prefixes.contains_key(&child_key) {
                    cache_hits += 1;
                } else {
                    let mut child = parent.fork();
                    let mut transitions = history.clone();
                    let transition = child.advance(action, false)?;
                    computed_steps += transition["physics_steps"].as_u64().unwrap();
                    transitions.push(transition);
                    prefixes.insert(child_key.clone(), (child, transitions));
                }
                prefix = child_key;
            }
            let (leaf, transitions) = &prefixes[&prefix];
            candidates.push(json!({"actions": sequence, "transitions": transitions, "observation": leaf.observe(false)}));
        }
        Ok(json!({
            "candidates": candidates,
            "computed_physics_steps": computed_steps,
            "computed_actions": prefixes.len() - 1,
            "cache_hits": cache_hits,
            "worker_elapsed_ms": started.elapsed().as_secs_f64() * 1000.0
        }))
    }

    fn fork(&self) -> Self {
        // Serialization omits pending soft-body updates that affect the next solve.
        let world = PhysicsWorld {
            gravity: self.world.gravity,
            integration_parameters: self.world.integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            collision_pipeline: CollisionPipeline::new(),
            islands: self.world.islands.clone(),
            broad_phase: self.world.broad_phase.clone(),
            narrow_phase: self.world.narrow_phase.clone(),
            bodies: self.world.bodies.clone(),
            colliders: self.world.colliders.clone(),
            impulse_joints: self.world.impulse_joints.clone(),
            multibody_joints: self.world.multibody_joints.clone(),
            soft_bodies: self.world.soft_bodies.clone(),
            ccd_solver: self.world.ccd_solver.clone(),
        };
        Self {
            world,
            scenario: self.scenario.clone(),
            payload: self.payload,
            gripper: self.gripper,
            anchors: self.anchors,
            position: self.position,
            angle: self.angle,
            step: self.step,
            physics_steps: self.physics_steps,
            torn_cells: self.torn_cells,
            force: self.force,
            max_force: self.max_force,
            done: self.done,
            outcome: self.outcome.clone(),
            initial_mass: self.initial_mass,
        }
    }

    fn new(scenario: Scenario) -> Result<Self, String> {
        scenario.validate()?;
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        world.integration_parameters.dt = DT / scenario.timestep_divisor as f32;
        world.integration_parameters.num_solver_iterations = SUBSTEPS;
        world.integration_parameters.soft_bodies.max_extra_substeps = 0;
        let gripper = world
            .bodies
            .insert(RigidBodyBuilder::kinematic_position_based());
        let (payload, _) = world.insert(
            RigidBodyBuilder::dynamic()
                .can_sleep(false)
                .linear_damping(1.0)
                .angular_damping(1.0),
            ColliderBuilder::cuboid(0.2, 0.12, 0.12)
                .mass(0.2)
                .sensor(true),
        );
        let grip = GenericJointBuilder::new(
            JointAxesMask::LIN_Z | JointAxesMask::ANG_X | JointAxesMask::ANG_Y,
        )
        .motor_model(JointAxis::LinX, MotorModel::ForceBased)
        .motor_model(JointAxis::LinY, MotorModel::ForceBased)
        .motor_model(JointAxis::AngZ, MotorModel::ForceBased)
        .motor_position(JointAxis::LinX, 0.0, 4000.0, 50.0)
        .motor_position(JointAxis::LinY, 0.0, 4000.0, 50.0)
        .motor_position(JointAxis::AngZ, 0.0, 0.8, 0.12);
        world.insert_impulse_joint(gripper, payload, grip);
        let anchors = [
            world.bodies.insert(RigidBodyBuilder::fixed()),
            world.bodies.insert(RigidBodyBuilder::fixed()),
        ];
        for (side, anchor) in anchors.iter().enumerate() {
            let sign = if side == 0 { -1.0 } else { 1.0 };
            let center = sign * (0.2 + scenario.length / 2.0);
            let handle = world.insert_soft_body(
                SoftBodyBuilder::cuboid(
                    Vector::new(center, 0.0, 0.0),
                    Vector::new(
                        scenario.length / 2.0,
                        scenario.thickness,
                        scenario.thickness,
                    ),
                    7,
                    3,
                    3,
                )
                .particle_mass(0.003)
                .cell_model(SoftBodyCellModel::Corotational)
                .material(SoftBodyMaterial {
                    young_modulus: scenario.young_modulus,
                    poisson_ratio: 0.3,
                    elastic_damping_ratio: 1.0,
                    tear_strain: Some(scenario.tear_strain * scenario.weakness[side]),
                    min_piece: Some(1),
                    ..Default::default()
                }),
            );
            let body = &mut world.soft_bodies[handle];
            for i in 0..body.num_particles() {
                let x = body.particle_position(i).x.abs();
                if (x - 0.2).abs() < 1e-4 {
                    body.attach_particle(i, payload, &world.bodies);
                } else if (x - (0.2 + scenario.length)).abs() < 1e-4 {
                    body.attach_particle(i, *anchor, &world.bodies);
                }
            }
        }
        let initial_mass = world.soft_bodies.iter().map(|(_, b)| b.mass()).sum();
        let mut result = Self {
            world,
            scenario,
            payload,
            gripper,
            anchors,
            position: [0.0; 3],
            angle: 0.0,
            step: 0,
            physics_steps: 0,
            torn_cells: 0,
            force: 0.0,
            max_force: 0.0,
            done: false,
            outcome: "running".into(),
            initial_mass,
        };
        for _ in 0..8 * result.scenario.timestep_divisor {
            result.world.step();
        }
        result.validate()?;
        if result.connectivity() != [true, true] {
            return Err("fixture lost a connection during initialization".into());
        }
        Ok(result)
    }

    fn connectivity(&self) -> [bool; 2] {
        let mut result = [false; 2];
        for (_, body) in self.world.soft_bodies.iter() {
            let attachments = body.particle_attachments();
            if attachments.iter().any(|a| a.body == self.payload) {
                for (side, anchor) in self.anchors.iter().enumerate() {
                    result[side] |= attachments.iter().any(|a| a.body == *anchor);
                }
            }
        }
        result
    }

    fn damage(&mut self, side: usize) -> Result<usize, String> {
        if side > 1 {
            return Err("damage side must be 0 or 1".into());
        }
        if !self.connectivity()[side] {
            return Ok(0);
        }
        // A blade intervention severs a whole cross-section; natural tears remain strain-driven.
        // Splitting can move the surviving load path to a new soft-body handle.
        let paths: Vec<_> = self
            .world
            .soft_bodies
            .iter()
            .filter_map(|(handle, body)| {
                let attachments = body.particle_attachments();
                (attachments.iter().any(|a| a.body == self.payload)
                    && attachments.iter().any(|a| a.body == self.anchors[side]))
                .then_some((handle, body.center_of_mass().x))
            })
            .collect();
        let mut count = 0;
        for (handle, x) in paths {
            let blade = [
                Vector::new(x, -5.0, -5.0),
                Vector::new(x, 5.0, -5.0),
                Vector::new(x, 0.0, 5.0),
            ];
            count += self
                .world
                .cut_soft_body(handle, &blade)
                .map_or(0, |event| event.torn_cells.len());
        }
        self.torn_cells += count;
        self.validate()?;
        Ok(count)
    }

    fn validate(&self) -> Result<(), String> {
        let mut mass = 0.0;
        for (_, body) in self.world.soft_bodies.iter() {
            body.validate_topology()
                .map_err(|e| format!("invalid topology: {e:?}"))?;
            mass += body.mass();
            if body
                .particles()
                .iter()
                .any(|p| !p.position().is_finite() || !p.velocity().is_finite())
            {
                return Err("non-finite particle state".into());
            }
        }
        if (mass - self.initial_mass).abs() > 2e-5 {
            return Err("mass changed during tearing".into());
        }
        if !self.force.is_finite() || !mass.is_finite() {
            return Err("non-finite force".into());
        }
        let payload = &self.world.bodies[self.payload];
        if !payload.translation().is_finite()
            || !payload.rotation().is_finite()
            || !payload.linvel().is_finite()
            || !payload.angvel().is_finite()
        {
            return Err("non-finite component state".into());
        }
        Ok(())
    }

    fn observe(&self, geometry: bool) -> Value {
        let connection = self.connectivity();
        let payload = &self.world.bodies[self.payload];
        let particles: Vec<_> = self
            .world
            .soft_bodies
            .iter()
            .flat_map(|(_, b)| b.particles())
            .collect();
        let mean = particles
            .iter()
            .map(|p| p.position() * p.mass())
            .sum::<Vector>()
            / self.initial_mass;
        let variance = particles
            .iter()
            .map(|p| (p.position() - mean).powf(2.0) * p.mass())
            .sum::<Vector>()
            / self.initial_mass;
        let low = particles
            .iter()
            .fold(Vector::splat(f32::INFINITY), |a, p| a.min(p.position()));
        let high = particles
            .iter()
            .fold(Vector::splat(f32::NEG_INFINITY), |a, p| a.max(p.position()));
        let mut data = json!({
            "position": payload.translation().to_array(), "angle": payload.rotation().to_scaled_axis().z, "connected": connection,
            "gripper_position": self.position, "gripper_angle": self.angle,
            "velocity": payload.linvel().to_array(), "angular_velocity": payload.angvel().z,
            "force": self.force, "max_force": self.max_force, "force_limit": self.scenario.force_limit,
            "step": self.step, "torn_cells": self.torn_cells, "done": self.done,
            "outcome": self.outcome, "length": self.scenario.length,
            "thickness": self.scenario.thickness, "num_bodies": self.world.soft_bodies.len(),
            "observation_mode": "oracle", "simulation_time": self.physics_steps as f32 * self.world.integration_parameters.dt,
            "shape": [mean.x, mean.y, mean.z, variance.x.sqrt(), variance.y.sqrt(), variance.z.sqrt(), low.x, high.x, low.y, high.y],
        });
        if geometry {
            data["geometry"] = json!(self.world.soft_bodies.iter().map(|(_, b)| {
                json!({"points": b.particles().iter().map(|p| p.position().to_array()).collect::<Vec<_>>(),
                    "cells": b.cells().iter().map(|c| c.vertices).collect::<Vec<_>>()})
            }).collect::<Vec<_>>());
        }
        data
    }

    fn advance(&mut self, action: &str, geometry: bool) -> Result<Value, String> {
        if !ACTIONS.contains(&action) {
            return Err(format!("unknown action: {action}"));
        }
        if self.done {
            return Err("episode is terminal; reset before stepping".into());
        }
        if action == "stop" {
            self.done = true;
            self.outcome = "stopped".into();
            return Ok(
                json!({"observation": self.observe(geometry), "physics_steps": 0,
                    "torn_cells": 0, "simulation_ms": 0.0}),
            );
        }
        let (delta, rotation) = match action {
            "pull" => ([0.0, 0.045, 0.0], 0.0),
            "peel_left" => ([-0.025, 0.025, 0.0], -0.13),
            "peel_right" => ([0.025, 0.025, 0.0], 0.13),
            "probe" => ([0.0, 0.006, 0.0], 0.0),
            "unload" => ([0.0, -0.02, 0.0], 0.0),
            _ => unreachable!(),
        };
        let start = Vector::from_array(self.position);
        let end = (start + Vector::from_array(delta))
            .clamp(Vector::new(-0.3, -0.04, 0.0), Vector::new(0.3, 1.2, 0.0));
        let end_angle = (self.angle + rotation).clamp(-0.65, 0.65);
        let (collision_send, _collisions) = mpsc::channel();
        let (force_send, _forces) = mpsc::channel();
        let (tear_send, tears) = mpsc::channel();
        let events = ChannelEventCollector::new(collision_send, force_send, tear_send);
        let before = self.torn_cells;
        let mut peak: f32 = 0.0;
        let mut steps = 0;
        let timer = Instant::now();
        let action_steps = ACTION_STEPS * self.scenario.timestep_divisor;
        for i in 1..=action_steps {
            let t = i as f32 / action_steps as f32;
            let p = start.lerp(end, t);
            let a = self.angle + (end_angle - self.angle) * t;
            self.world.bodies[self.gripper].set_next_kinematic_position(Pose::from_parts(
                p,
                Rotation::from_scaled_axis(Vector::Z * a),
            ));
            self.world.step_with_events(&(), &events);
            steps += 1;
            // Sum magnitudes so opposing attachment loads cannot cancel out of the force budget.
            let force: f32 = self
                .world
                .soft_bodies
                .iter()
                .flat_map(|(_, b)| b.particle_attachments())
                .filter(|a| a.body == self.payload)
                .map(|a| {
                    a.impulse().length() * SUBSTEPS as f32 / self.world.integration_parameters.dt
                })
                .sum();
            peak = peak.max(force);
            self.torn_cells += tears.try_iter().map(|e| e.torn_cells.len()).sum::<usize>();
            self.position = p.to_array();
            if force > self.scenario.force_limit {
                self.angle = a;
                self.done = true;
                self.outcome = "force_violation".into();
                break;
            }
        }
        if !self.done {
            self.angle = end_angle;
        }
        self.force = peak;
        self.max_force = self.max_force.max(peak);
        self.step += 1;
        self.physics_steps += steps;
        if !self.done && self.scenario.damage_step == Some(self.step) {
            self.damage(self.scenario.damage_side)?;
        }
        if !self.done
            && self.connectivity() == [false; 2]
            && self.world.bodies[self.payload].translation().y >= 0.32
        {
            self.done = true;
            self.outcome = "success".into();
        }
        if !self.done && self.step >= self.scenario.max_steps {
            self.done = true;
            self.outcome = "timeout".into();
        }
        self.validate()?;
        Ok(
            json!({"observation": self.observe(geometry), "physics_steps": steps,
            "torn_cells": self.torn_cells - before, "simulation_ms": timer.elapsed().as_secs_f64() * 1000.0}),
        )
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Reset {
        scenario: Scenario,
    },
    Step {
        action: String,
        #[serde(default)]
        geometry: bool,
    },
    Evaluate {
        actions: Vec<Vec<String>>,
    },
    EvaluateShared {
        actions: Vec<Vec<String>>,
    },
    Observe {
        #[serde(default)]
        geometry: bool,
    },
    Damage {
        side: usize,
    },
    Save {
        name: String,
    },
    Restore {
        name: String,
    },
    Quit,
}

fn handle(
    request: Request,
    env: &mut Option<Environment>,
    saved: &mut Option<(String, Environment)>,
) -> Result<Value, String> {
    if let Request::Reset { scenario } = request {
        let next = Environment::new(scenario)?;
        let obs = next.observe(false);
        *env = Some(next);
        *saved = None;
        return Ok(json!({"observation": obs}));
    }
    let current = env.as_mut().ok_or("reset required")?;
    match request {
        Request::Step { action, geometry } => current.advance(&action, geometry),
        Request::EvaluateShared { actions } => current.evaluate_shared(actions),
        Request::Observe { geometry } => Ok(json!({"observation": current.observe(geometry)})),
        Request::Damage { side } => {
            if current.done {
                return Err("episode is terminal; reset before damage".into());
            }
            let count = current.damage(side)?;
            Ok(json!({"observation": current.observe(false), "torn_cells": count}))
        }
        Request::Save { name } => {
            *saved = Some((name, current.fork()));
            Ok(json!({"saved": true}))
        }
        Request::Restore { name } => {
            let (key, snapshot) = saved.as_ref().ok_or("no snapshot")?;
            if key != &name {
                return Err("unknown snapshot".into());
            }
            *current = snapshot.fork();
            Ok(json!({"observation": current.observe(false)}))
        }
        Request::Evaluate { actions } => {
            if current.done {
                return Err("episode is terminal; reset before evaluating".into());
            }
            if actions.is_empty()
                || actions.len() > 6
                || actions.iter().any(|seq| seq.is_empty() || seq.len() > 4)
            {
                return Err("evaluate accepts 1..6 sequences of 1..4 actions".into());
            }
            if actions
                .iter()
                .flatten()
                .any(|a| !ACTIONS.contains(&a.as_str()))
            {
                return Err("unknown candidate action".into());
            }
            let results: Result<Vec<_>, String> = actions.iter().map(|sequence| {
                let mut branch = current.fork();
                // External damage is hidden from hypothetical rollouts, like a future disturbance.
                branch.scenario.damage_step = None;
                let mut transitions = Vec::new();
                for action in sequence {
                    if branch.done { break; }
                    transitions.push(branch.advance(action, false)?);
                }
                Ok(json!({"actions": sequence, "transitions": transitions, "observation": branch.observe(false)}))
            }).collect();
            Ok(json!({"candidates": results?}))
        }
        Request::Quit | Request::Reset { .. } => unreachable!(),
    }
}

fn main() {
    let mut env = None;
    let mut saved = None;
    for line in io::stdin().lock().lines() {
        let result = match line {
            Ok(line) => match serde_json::from_str::<Request>(&line) {
                Ok(Request::Quit) => break,
                Ok(request) => handle(request, &mut env, &mut saved),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        };
        let reply = match result {
            Ok(value) => json!({"ok": true, "result": value}),
            Err(error) => json!({"ok": false, "error": error}),
        };
        println!("{reply}");
        if io::stdout().flush().is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_load_matches_execution_after_repeated_tearing() {
        let scenario: Scenario = serde_json::from_value(json!({
            "length": 0.6,
            "thickness": 0.06789387989724886,
            "young_modulus": 2194.8282687962505,
            "tear_strain": 0.19235533055977147,
            "weakness": [0.5967275301801319, 1.0],
            "force_limit": 11.13208238092309
        }))
        .unwrap();
        let mut env = Some(Environment::new(scenario).unwrap());
        let mut saved = None;
        for action in [
            "pull",
            "peel_right",
            "pull",
            "pull",
            "pull",
            "pull",
            "peel_left",
            "peel_left",
        ] {
            env.as_mut().unwrap().advance(action, false).unwrap();
        }
        let before = env.as_ref().unwrap().observe(false);
        let candidates = handle(
            Request::Evaluate {
                actions: vec![vec!["pull".into()]],
            },
            &mut env,
            &mut saved,
        )
        .unwrap();
        assert_eq!(env.as_ref().unwrap().observe(false), before);
        let actual = env.as_mut().unwrap().advance("pull", false).unwrap();
        assert_eq!(
            candidates["candidates"][0]["observation"],
            actual["observation"]
        );
    }

    #[test]
    fn forks_and_restores_match_replay_across_damage_boundaries() {
        let actions = [
            "pull",
            "peel_right",
            "probe",
            "peel_left",
            "pull",
            "unload",
            "pull",
            "pull",
        ];
        for damage_step in [None, Some(3), Some(5)] {
            let scenario = Scenario {
                force_limit: 1000.0,
                damage_step,
                ..Scenario::default()
            };
            let mut original = Environment::new(scenario.clone()).unwrap();
            for offset in 0..actions.len() {
                for action in &ACTIONS[..5] {
                    let mut replay = Environment::new(scenario.clone()).unwrap();
                    for previous in &actions[..offset] {
                        replay.advance(previous, false).unwrap();
                    }
                    let actual = replay.advance(action, false).unwrap();
                    let mut fork = original.fork();
                    let prediction = fork.advance(action, false).unwrap();
                    assert_eq!(
                        prediction["observation"], actual["observation"],
                        "offset {offset}, action {action}"
                    );
                    fork.validate().unwrap();
                }
                let saved = original.fork();
                let after = original.advance(actions[offset], false).unwrap();
                original = saved.fork();
                let restored_after = original.advance(actions[offset], false).unwrap();
                assert_eq!(after["observation"], restored_after["observation"]);
            }
        }
    }

    #[test]
    fn tear_changes_connectivity_without_losing_mass() {
        let mut env = Environment::new(Scenario::default()).unwrap();
        assert_eq!(env.connectivity(), [true, true]);
        assert!(env.damage(0).unwrap() > 0);
        assert_eq!(env.connectivity(), [false, true]);
        env.damage(1).unwrap();
        assert_eq!(env.connectivity(), [false, false]);
        env.validate().unwrap();
    }

    #[test]
    fn invalid_scenario_is_rejected() {
        assert!(
            Environment::new(Scenario {
                thickness: -1.0,
                ..Scenario::default()
            })
            .is_err()
        );
        assert!(
            Environment::new(Scenario {
                young_modulus: f32::NAN,
                ..Scenario::default()
            })
            .is_err()
        );
    }

    #[test]
    fn damage_follows_load_paths_after_partial_cell_tearing() {
        let base = bincode::serialize(&Environment::new(Scenario::default()).unwrap()).unwrap();
        let mut checked = 0;
        for cell in 0..120 {
            let mut env: Environment = bincode::deserialize(&base).unwrap();
            let handle = env.world.soft_bodies.iter().next().unwrap().0;
            env.world.tear_soft_body(handle, &[], &[cell]);
            if env.connectivity()[0] {
                assert!(env.damage(0).unwrap() > 0, "cell {cell}");
                assert!(!env.connectivity()[0], "cell {cell}");
                env.validate().unwrap();
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn stop_is_not_success_and_terminal_step_is_rejected() {
        let mut env = Environment::new(Scenario::default()).unwrap();
        env.advance("stop", false).unwrap();
        assert_eq!(env.outcome, "stopped");
        assert!(env.advance("pull", false).is_err());
    }
}
