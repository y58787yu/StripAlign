// Transport writes physical energy deposits and separate truth; no hit smearing.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "G4Box.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4MuonMinus.hh"
#include "G4MuonPlus.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleGun.hh"
#include "G4PhysListFactory.hh"
#include "G4PhysicalConstants.hh"
#include "G4ProductionCuts.hh"
#include "G4Region.hh"
#include "G4RotationMatrix.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4Transform3D.hh"
#include "G4UImanager.hh"
#include "G4UserEventAction.hh"
#include "G4UserLimits.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VPhysicalVolume.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace fs = std::filesystem;
struct Config {
  std::string geometry, output, spectrum, particle = "mu-", source_mode = "mono";
  std::string source_sampler = "top-trigger", physics = "FTFP_BERT_EMZ";
  std::string angular_sampling = "original";
  double focus_angle_deg = 10., focus_probability = .9;
  int events = 1000;
  long seed = 1729;
  double thickness = .320, pitch = .242, sensor_width = 95.;
  double absorber = 450., absorber_width = 200., absorber_start_z = 770.;

  double trigger_width = 100., trigger_thickness = 5., trigger_threshold = .1, trigger_window = 100.;
  double upper_trigger_z = -20., lower_trigger_z = 1240., source_z = -30., source_width = 1000.;
  double momentum_gev = 10., theta_max_deg = 20., step_um = 5., silicon_cut_um = 1.;
};
struct Plane {
  double x = 0., y = 0., z = 0., angle = 0., rx = 0., ry = 0.;
  G4RotationMatrix rotation, inverse;
  G4ThreeVector origin;
};
struct SpectrumBin {
  double lo, hi, flux, cdf, positive_fraction;
};
struct Truth {
  bool valid = false;
  G4ThreeVector world, local, direction;
  double kinetic = 0., time = 0.;
};
struct TriggerDeposit {
  double time, energy;
};
// Numeric per-event buffer: formatting is delayed until trigger eligibility is known.
struct SiliconStep {
  int plane, track_id, parent_id, pdg_id;
  std::array<double, 3> mid, direction, pre, post;
  double edep, length, pre_time, post_time;
};
struct EventRecord {
  int id = 0, primary_pdg = 13;
  double initial_p = 0., momentum_pdf = 0., angular_pdf = 0., area_pdf = 0.;
  double sampling_weight = 1., proposal_angular_pdf = 0.;
  int angular_component = 0;
  G4ThreeVector source, direction;
  std::array<std::vector<TriggerDeposit>, 2> trigger;
  std::array<double, 12> deposited{};
  std::array<Truth, 12> truth{};
};
Config cfg;
std::array<Plane, 12> planes;
EventRecord event_record;
std::ofstream steps, crossings, events_file;
long long n_steps = 0, n_cross = 0, n_trigger = 0, n_full = 0, n_any_silicon = 0;
long long n_steps_written = 0, n_cross_written = 0, n_detail_events = 0, n_events_completed = 0;
std::vector<SiliconStep> step_buffer;
double total_silicon_edep = 0., written_silicon_edep = 0.;
double weight_sum = 0., weight_square_sum = 0., trigger_weight_sum = 0., full_weight_sum = 0.;
double weight_min = std::numeric_limits<double>::infinity(), weight_max = 0.;
// Density per unit solid angle, including uniform azimuth. theta=0 is finite.
double angularDensity(double cos_theta, double maximum_deg) {
  if (!(maximum_deg > 0. && maximum_deg < 89.))
    throw std::runtime_error("Angular density needs 0 < maximum < 89 deg");
  const double cmin = std::cos(maximum_deg * deg);
  if (cos_theta < cmin || cos_theta > 1.) return 0.;
  const double normalization = -std::expm1(4. * std::log(cmin));
  return 4. * cos_theta * cos_theta * cos_theta / (twopi * normalization);
}
void writeStep(const SiliconStep& h) {
  steps << event_record.id << ',' << h.plane << ',' << h.mid[0] << ',' << h.mid[1] << ',' << h.mid[2]
        << ',' << h.edep << ',' << h.length << ',' << h.direction[0] << ',' << h.direction[1] << ','
        << h.direction[2] << ',' << h.track_id << ',' << h.parent_id << ',' << h.pre[0] << ','
        << h.pre[1] << ',' << h.pre[2] << ',' << h.post[0] << ',' << h.post[1] << ',' << h.post[2]
        << ',' << h.pre_time << ',' << h.post_time << ',' << h.pdg_id << '\n';
  ++n_steps_written;
  written_silicon_edep += h.edep;
}

std::string jsonString(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '\\' || c == '\"') out += '\\';
    if (c == '\n')
      out += "\\n";
    else if (c == '\r')
      out += "\\r";
    else
      out += c;
  }
  return out + '\"';
}
G4ThreeVector toLocal(const G4ThreeVector& world, int j) {
  return planes[j].inverse * (world - planes[j].origin) / mm;
}
void loadGeometry() {
  const std::array<double, 6> z = {0., 100., 200., 450., 600., 750.};
  for (int j = 0; j < 12; ++j) {
    planes[j].z = z[j / 2] + (j % 2) * 5.;
    planes[j].angle = (j % 2) * halfpi;
  }
  if (!cfg.geometry.empty()) {
    std::ifstream in(cfg.geometry);
    if (!in) throw std::runtime_error("Cannot read geometry: " + cfg.geometry);
    std::string line;
    std::array<bool, 12> seen{};
    int number = 0;
    while (std::getline(in, line)) {
      ++number;
      const auto first = line.find_first_not_of(" \t\r");
      if (first == std::string::npos || line[first] == '#') continue;
      for (char& c : line)
        if (c == ',') c = ' ';
      std::istringstream row(line);
      int j;
      Plane p;
      if (!(row >> j)) {
        if (line.find("plane") != std::string::npos) continue;
        throw std::runtime_error("Non-numeric geometry row " + std::to_string(number));
      }
      if (!(row >> p.x >> p.y >> p.z >> p.angle) || j < 0 || j >= 12 || seen[j])
        throw std::runtime_error("Invalid geometry row " + std::to_string(number));
      std::vector<double> extra;
      double v;
      while (row >> v) extra.push_back(v);
      if (!row.eof() || (!extra.empty() && extra.size() != 2))
        throw std::runtime_error("Geometry needs 5 columns, or 7 with rx_rad,ry_rad");
      if (extra.size() == 2) {
        p.rx = extra[0];
        p.ry = extra[1];
      }
      for (double value : {p.x, p.y, p.z, p.angle, p.rx, p.ry})
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite geometry");
      planes[j] = p;
      seen[j] = true;
    }
    for (bool found : seen)
      if (!found) throw std::runtime_error("Geometry must define all twelve planes");
  }
  for (auto& p : planes) {
    G4RotationMatrix rz, ry, rx;
    rz.rotateZ(p.angle);
    ry.rotateY(p.ry);
    rx.rotateX(p.rx);
    p.rotation = rz * ry * rx;
    p.inverse = p.rotation.inverse();
    p.origin = G4ThreeVector(p.x * mm, p.y * mm, p.z * mm);
  }
}
void writeGeometry() {
  std::ofstream file(fs::path(cfg.output) / "geometry_truth.csv");
  file << std::setprecision(17);
  file << "plane,active,x_mm,y_mm,z_mm,angle_rad,rx_rad,ry_rad,r00,r01,r02,r10,r11,r12,r20,r21,r22\n";
  for (int j = 0; j < 12; ++j) {
    const auto& p = planes[j];
    const auto& r = p.rotation;
    file << j << ',' << 1 << ',' << p.x << ',' << p.y << ',' << p.z << ',' << p.angle << ',' << p.rx
         << ',' << p.ry << ',' << r.xx() << ',' << r.xy() << ',' << r.xz() << ',' << r.yx() << ','
         << r.yy() << ',' << r.yz() << ',' << r.zx() << ',' << r.zy() << ',' << r.zz() << '\n';
  }
}
class Detector final : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* materials = G4NistManager::Instance();
    double halfxy = std::max(1000., cfg.source_width / 2 + 100.);
    double halfz =
        std::max({1600., std::abs(cfg.source_z) + 100., std::abs(cfg.lower_trigger_z) + 100.,
                  std::abs(cfg.absorber_start_z) + cfg.absorber + 100.});
    for (const auto& p : planes) {
      halfxy = std::max({halfxy, std::abs(p.x) + cfg.sensor_width, std::abs(p.y) + cfg.sensor_width});
      halfz = std::max(halfz, std::abs(p.z) + cfg.sensor_width);
    }
    const auto worldMaterial = "G4_AIR";
    auto* worldLV = new G4LogicalVolume(new G4Box("World", halfxy * mm, halfxy * mm, halfz * mm),
                                        materials->FindOrBuildMaterial(worldMaterial), "World");
    auto* world =
        new G4PVPlacement(nullptr, G4ThreeVector(), worldLV, "World", nullptr, false, 0, true);
    auto* region = new G4Region("SiliconRegion");
    auto* cuts = new G4ProductionCuts();
    cuts->SetProductionCut(cfg.silicon_cut_um * um);
    region->SetProductionCuts(cuts);
    for (int j = 0; j < 12; ++j) {
      auto* lv =
          new G4LogicalVolume(new G4Box("SiBox" + std::to_string(j), cfg.sensor_width * mm / 2,
                                        cfg.sensor_width * mm / 2, cfg.thickness * mm / 2),
                              materials->FindOrBuildMaterial("G4_Si"), "SiLV" + std::to_string(j));
      lv->SetUserLimits(new G4UserLimits(cfg.step_um * um));
      region->AddRootLogicalVolume(lv);
      new G4PVPlacement(G4Transform3D(planes[j].rotation, planes[j].origin), lv, "Silicon", worldLV,
                        false, j, true);
    }
    if (cfg.absorber > 0.) {
      auto* lv = new G4LogicalVolume(new G4Box("AbsorberBox", cfg.absorber_width * mm / 2,
                                               cfg.absorber_width * mm / 2, cfg.absorber * mm / 2),
                                     materials->FindOrBuildMaterial("G4_Pb"), "AbsorberLV");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (cfg.absorber_start_z + cfg.absorber / 2) * mm),
                        lv, "LowerAbsorber", worldLV, false, 0, true);
    }
    for (int k = 0; k < 2; ++k) {
      const std::string name = k == 0 ? "UpperTrigger" : "LowerTrigger";
      auto* lv = new G4LogicalVolume(
          new G4Box(name + "Box", cfg.trigger_width * mm / 2, cfg.trigger_width * mm / 2,
                    cfg.trigger_thickness * mm / 2),
          materials->FindOrBuildMaterial("G4_PLASTIC_SC_VINYLTOLUENE"), name + "LV");
      new G4PVPlacement(
          nullptr, G4ThreeVector(0, 0, (k == 0 ? cfg.upper_trigger_z : cfg.lower_trigger_z) * mm), lv,
          name, worldLV, false, k, true);
    }
    return world;
  }
};
class Primary final : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  std::vector<SpectrumBin> spectrum;
  double spectrum_norm = 0.;

 public:
  Primary() {
    if (cfg.particle == "mu+")
      gun.SetParticleDefinition(G4MuonPlus::MuonPlusDefinition());
    else
      gun.SetParticleDefinition(G4MuonMinus::MuonMinusDefinition());
    if (cfg.source_mode == "cosmic") {
      std::ifstream in(cfg.spectrum);
      if (!in) throw std::runtime_error("Cannot read spectrum: " + cfg.spectrum);
      std::string line;
      double previous_hi = 0.;
      while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        for (char& c : line)
          if (c == ',') c = ' ';
        std::istringstream row(line);
        double lo, hi, flux;
        if (!(row >> lo)) {
          if (line.find("lo") != std::string::npos) continue;
          throw std::runtime_error("Bad spectrum row");
        }
        if (!(row >> hi >> flux) || !std::isfinite(lo) || !std::isfinite(hi) ||
            !std::isfinite(flux) || !(lo > 0. && hi > lo && flux >= 0. && lo >= previous_hi))
          throw std::runtime_error("Invalid/overlapping spectrum bins");
        double positive_fraction = .5;
        if (row >> positive_fraction) {
          if (!std::isfinite(positive_fraction) || positive_fraction < 0. || positive_fraction > 1.)
            throw std::runtime_error("Invalid positive-muon fraction");
        } else if (cfg.particle == "mixed")
          throw std::runtime_error(
              "mixed particle mode requires spectrum fourth column positive_fraction");
        if (row.fail() && !row.eof()) throw std::runtime_error("Bad probability column");
        std::string excess;
        if (row >> excess) throw std::runtime_error("Unexpected spectrum column");
        spectrum_norm += flux * (hi - lo);
        spectrum.push_back({lo, hi, flux, spectrum_norm, positive_fraction});
        previous_hi = hi;
      }
      if (spectrum_norm <= 0. || !std::isfinite(spectrum_norm))
        throw std::runtime_error("Spectrum has no positive integral");
      for (auto& b : spectrum) b.cdf /= spectrum_norm;
    }
  }
  void GeneratePrimaries(G4Event* e) override {
    event_record = EventRecord{};
    step_buffer.clear();
    event_record.id = e->GetEventID();
    double p = cfg.momentum_gev;
    if (!spectrum.empty()) {
      const double r = G4UniformRand();
      const SpectrumBin* bin = &spectrum.back();
      for (const auto& candidate : spectrum)
        if (r < candidate.cdf) {
          bin = &candidate;
          break;
        }
      p = bin->lo + (bin->hi - bin->lo) * G4UniformRand();
      event_record.momentum_pdf = bin->flux / spectrum_norm;
      if (cfg.particle == "mixed") {
        if (G4UniformRand() < bin->positive_fraction)
          gun.SetParticleDefinition(G4MuonPlus::MuonPlusDefinition());
        else
          gun.SetParticleDefinition(G4MuonMinus::MuonMinusDefinition());
      }
    }
    G4ThreeVector direction, position;
    {
      double sampling_max = cfg.theta_max_deg;
      if (cfg.angular_sampling == "mixture") {
        event_record.angular_component = G4UniformRand() < cfg.focus_probability ? 1 : 0;
        if (event_record.angular_component == 1) sampling_max = cfg.focus_angle_deg;
      }
      const double cmin = std::cos(sampling_max * deg), c4 = std::pow(cmin, 4);
      const double ct = sampling_max > 0. ? std::pow(c4 + G4UniformRand() * (1. - c4), .25) : 1.;
      const double st = std::sqrt(std::max(0., 1. - ct * ct)), phi = twopi * G4UniformRand();
      direction = G4ThreeVector(st * std::cos(phi), st * std::sin(phi), ct);
      // Normal-area cos^2 intensity times the horizontal-area projection cos(theta).
      event_record.angular_pdf =
          cfg.theta_max_deg > 0. ? 4. * std::pow(ct, 3) / (twopi * (1. - c4)) : 0.;
      event_record.proposal_angular_pdf = event_record.angular_pdf;
      if (cfg.angular_sampling == "mixture") {
        event_record.angular_pdf = angularDensity(ct, cfg.theta_max_deg);
        event_record.proposal_angular_pdf =
            cfg.focus_probability * angularDensity(ct, cfg.focus_angle_deg) +
            (1. - cfg.focus_probability) * event_record.angular_pdf;
        if (!(event_record.proposal_angular_pdf > 0.))
          throw std::runtime_error("Zero mixture proposal density");
        event_record.sampling_weight = event_record.angular_pdf / event_record.proposal_angular_pdf;
      }
      const bool anchored = cfg.source_sampler == "top-trigger";
      const double width = anchored ? cfg.trigger_width : cfg.source_width,
                   z = anchored ? cfg.upper_trigger_z : cfg.source_z;
      position = G4ThreeVector((G4UniformRand() - .5) * width * mm,
                               (G4UniformRand() - .5) * width * mm, z * mm);
      if (anchored) position += (cfg.source_z - cfg.upper_trigger_z) * mm / direction.z() * direction;
      event_record.area_pdf = 1. / (width * width);
    }
    const double mass = gun.GetParticleDefinition()->GetPDGMass();
    gun.SetParticleEnergy(std::sqrt(p * p * GeV * GeV + mass * mass) - mass);
    gun.SetParticlePosition(position);
    gun.SetParticleMomentumDirection(direction);
    gun.SetParticleTime(0.);
    gun.GeneratePrimaryVertex(e);
    event_record.initial_p = p;
    event_record.source = position / mm;
    event_record.direction = direction;
    event_record.primary_pdg = gun.GetParticleDefinition()->GetPDGEncoding();
  }
};
class Stepping final : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    auto* pre = step->GetPreStepPoint();
    auto* post = step->GetPostStepPoint();
    auto* volume = pre->GetPhysicalVolume();
    if (!volume) return;
    auto* track = step->GetTrack();
    const bool primary = track->GetParentID() == 0;
    const double edep = step->GetTotalEnergyDeposit() / MeV;
    const auto& name = volume->GetName();
    if (edep > 0. && (name == "UpperTrigger" || name == "LowerTrigger"))
      event_record.trigger[name == "UpperTrigger" ? 0 : 1].push_back(
          {pre->GetGlobalTime() / ns, edep});
    if (name != "Silicon") return;
    const int j = volume->GetCopyNo();
    const auto a = toLocal(pre->GetPosition(), j), b = toLocal(post->GetPosition(), j);
    if (primary && !event_record.truth[j].valid && a.z() <= 0. && b.z() >= 0. && b.z() > a.z()) {
      const double f = -a.z() / (b.z() - a.z());
      auto& t = event_record.truth[j];
      t.valid = true;
      t.local = a + f * (b - a);
      t.world = (pre->GetPosition() + f * (post->GetPosition() - pre->GetPosition())) / mm;
      t.direction = pre->GetMomentumDirection();
      t.kinetic =
          (pre->GetKineticEnergy() + f * (post->GetKineticEnergy() - pre->GetKineticEnergy())) / GeV;
      t.time = (pre->GetGlobalTime() + f * (post->GetGlobalTime() - pre->GetGlobalTime())) / ns;
      ++n_cross;
    }
    if (edep <= 0.) return;
    event_record.deposited[j] += edep;
    const auto mid = (a + b) * .5, direction = planes[j].inverse * pre->GetMomentumDirection();
    step_buffer.push_back({j,
                           track->GetTrackID(),
                           track->GetParentID(),
                           track->GetDefinition()->GetPDGEncoding(),
                           {mid.x(), mid.y(), mid.z()},
                           {direction.x(), direction.y(), direction.z()},
                           {a.x(), a.y(), a.z()},
                           {b.x(), b.y(), b.z()},
                           edep,
                           step->GetStepLength() / mm,
                           pre->GetGlobalTime() / ns,
                           post->GetGlobalTime() / ns});
    ++n_steps;
    total_silicon_edep += edep;
  }
};
class Events final : public G4UserEventAction {
 public:
  void EndOfEventAction(const G4Event*) override {
    int mask = 0, deposit_mask = 0;
    for (int j = 0; j < 12; ++j) {
      if (event_record.truth[j].valid) mask |= (1 << j);
      if (event_record.deposited[j] > 0.) deposit_mask |= (1 << j);
    }
    if (deposit_mask) ++n_any_silicon;
    double start = std::numeric_limits<double>::infinity();
    for (const auto& trigger : event_record.trigger)
      for (const auto& hit : trigger) start = std::min(start, hit.time);
    std::array<double, 2> gated{}, total{};
    for (int k = 0; k < 2; ++k)
      for (const auto& hit : event_record.trigger[k]) {
        total[k] += hit.energy;
        if (hit.time <= start + cfg.trigger_window) gated[k] += hit.energy;
      }
    const bool coincidence = gated[0] >= cfg.trigger_threshold && gated[1] >= cfg.trigger_threshold;
    if (coincidence) ++n_trigger;
    if (coincidence && mask == 4095) ++n_full;
    const auto& e = event_record;
    const bool save_detail = coincidence;
    ++n_events_completed;
    weight_sum += e.sampling_weight;
    weight_square_sum += e.sampling_weight * e.sampling_weight;
    weight_min = std::min(weight_min, e.sampling_weight);
    weight_max = std::max(weight_max, e.sampling_weight);
    if (coincidence) trigger_weight_sum += e.sampling_weight;
    if (coincidence && mask == 4095) full_weight_sum += e.sampling_weight;
    if (save_detail) {
      ++n_detail_events;
      for (const auto& hit : step_buffer) writeStep(hit);
    }
    events_file << e.id << ',' << e.initial_p << ',' << e.source.x() << ',' << e.source.y() << ','
                << e.source.z() << ',' << e.direction.x() << ',' << e.direction.y() << ','
                << e.direction.z() << ',' << gated[0] << ',' << gated[1] << ',' << coincidence << ','
                << mask << ',' << deposit_mask << ',' << total[0] << ',' << total[1] << ','
                << (std::isfinite(start) ? start : -1.) << ',' << e.momentum_pdf << ','
                << e.angular_pdf << ',' << e.area_pdf << ',' << e.primary_pdg << ','
                << e.sampling_weight << ',' << e.angular_component << ',' << e.angular_pdf << ','
                << e.proposal_angular_pdf << ',' << save_detail << '\n';
    for (int j = 0; j < 12; ++j)
      if (save_detail && e.truth[j].valid) {
        const auto& t = e.truth[j];
        crossings << e.id << ',' << j << ',' << t.local.x() << ',' << t.local.y() << ','
                  << t.local.z() << ',' << t.world.x() << ',' << t.world.y() << ',' << t.world.z()
                  << ',' << t.direction.x() << ',' << t.direction.y() << ',' << t.direction.z() << ','
                  << t.kinetic << ',' << e.deposited[j] << ',' << t.time << '\n';
        ++n_cross_written;
      }
  }
};
void help() {
  std::cout << R"HELP(Usage: alignment_truth --out NEW_DIR [options]
  --geometry FILE        12 rows: plane,x_mm,y_mm,z_mm,angle_rad[,rx_rad,ry_rad]
                         local-to-world R=Rz(angle)*Ry(ry)*Rx(rx)
  --source-mode mono|cosmic (default mono)
  --events 1000 --seed 1729 --particle mu-|mu+|mixed
  --momentum-gev 10       total momentum, not kinetic energy
  --spectrum FILE        cosmic mode lo,hi,flux[,positive_fraction]; flux per dp
                         mixed mode requires positive_fraction column
  --theta-max-deg 20      BASE distribution: cos^3(theta) per dOmega, horizontal area
  --angular-sampling original|mixture (default original; no extra RNG calls)
  --focus-angle-deg 10 --focus-probability 0.9
                         mixture retains broad support; event sampling_weight=p/q
                         sampling_weight must enter all population comparisons
  --source-sampler top-trigger|plane (default top-trigger)
  --source-width-mm 1000 --source-z-mm -30
                         top-trigger: uniform primary intercept at upper trigger
                         centre plane, back-projected to source z
  --thickness-mm 0.320 --sensor-width-mm 95 --step-um 5 --silicon-cut-um 1
  --absorber-mm 450 --absorber-start-z-mm 770 --absorber-width-mm 200
  --trigger-width-mm 100 --trigger-thickness-mm 5
  --upper-trigger-z-mm -20 --lower-trigger-z-mm 1240
  --trigger-threshold-mev 0.1 --trigger-window-ns 100 --physics FTFP_BERT_EMZ
Every generated event remains in events.csv with trigger status and sampling weight.
Detailed deposits and crossings are saved for trigger coincidences.
Triggered missing-plane events are retained; no truth, cluster or ADC selection.
Outputs are never overwritten.
All-descendant trigger deposits are summed in a common window from first deposit.
Single-sensor mode omits outer apparatus. Outputs are never overwritten.
)HELP";
}
double number(const std::string& s) {
  std::size_t n = 0;
  const double v = std::stod(s, &n);
  if (n != s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid finite number: " + s);
  return v;
}
long integer(const std::string& s) {
  std::size_t n = 0;
  const long v = std::stol(s, &n);
  if (n != s.size()) throw std::runtime_error("Invalid integer: " + s);
  return v;
}
void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
    const std::string v = argv[++i];
    if (a == "--geometry")
      cfg.geometry = v;
    else if (a == "--out")
      cfg.output = v;
    else if (a == "--spectrum")
      cfg.spectrum = v;
    else if (a == "--source-mode")
      cfg.source_mode = v;
    else if (a == "--source-sampler")
      cfg.source_sampler = v;
    else if (a == "--particle")
      cfg.particle = v;
    else if (a == "--angular-sampling")
      cfg.angular_sampling = v;
    else if (a == "--focus-angle-deg")
      cfg.focus_angle_deg = number(v);
    else if (a == "--focus-probability")
      cfg.focus_probability = number(v);
    else if (a == "--physics")
      cfg.physics = v;
    else if (a == "--events")
      cfg.events = static_cast<int>(integer(v));
    else if (a == "--seed")
      cfg.seed = integer(v);
    else if (a == "--thickness-mm")
      cfg.thickness = number(v);
    else if (a == "--sensor-width-mm")
      cfg.sensor_width = number(v);
    else if (a == "--momentum-gev")
      cfg.momentum_gev = number(v);
    else if (a == "--theta-max-deg")
      cfg.theta_max_deg = number(v);
    else if (a == "--step-um")
      cfg.step_um = number(v);
    else if (a == "--silicon-cut-um")
      cfg.silicon_cut_um = number(v);
    else if (a == "--absorber-mm")
      cfg.absorber = number(v);
    else if (a == "--absorber-start-z-mm")
      cfg.absorber_start_z = number(v);
    else if (a == "--absorber-width-mm")
      cfg.absorber_width = number(v);
    else if (a == "--trigger-width-mm")
      cfg.trigger_width = number(v);
    else if (a == "--trigger-thickness-mm")
      cfg.trigger_thickness = number(v);
    else if (a == "--trigger-threshold-mev")
      cfg.trigger_threshold = number(v);
    else if (a == "--trigger-window-ns")
      cfg.trigger_window = number(v);
    else if (a == "--upper-trigger-z-mm")
      cfg.upper_trigger_z = number(v);
    else if (a == "--lower-trigger-z-mm")
      cfg.lower_trigger_z = number(v);
    else if (a == "--source-z-mm")
      cfg.source_z = number(v);
    else if (a == "--source-width-mm")
      cfg.source_width = number(v);
    else
      throw std::runtime_error("Unknown argument: " + a);
  }
  if (cfg.output.empty()) throw std::runtime_error("--out required");
  if (cfg.angular_sampling != "original" && cfg.angular_sampling != "mixture")
    throw std::runtime_error("angular-sampling must be original or mixture");
  if (cfg.angular_sampling == "mixture" &&
      (cfg.focus_angle_deg <= 0. || cfg.focus_angle_deg >= cfg.theta_max_deg ||
       cfg.focus_probability <= 0. || cfg.focus_probability >= 1.))
    throw std::runtime_error(
        "mixture needs apparatus mode, 0 < focus angle < theta-max, 0 < focus probability < 1");
  if (cfg.events < 1 || cfg.seed <= 0) throw std::runtime_error("events and seed must be positive");
  if (cfg.source_mode != "mono" && cfg.source_mode != "cosmic")
    throw std::runtime_error("Bad source-mode");
  if (cfg.source_sampler != "top-trigger" && cfg.source_sampler != "plane")
    throw std::runtime_error("Bad source-sampler");
  if (cfg.particle != "mu-" && cfg.particle != "mu+" && cfg.particle != "mixed")
    throw std::runtime_error("particle must be mu-, mu+ or mixed");
  if (cfg.particle == "mixed" && cfg.source_mode != "cosmic")
    throw std::runtime_error("mixed particles require a cosmic spectrum");
  if ((cfg.source_mode == "cosmic") != (!cfg.spectrum.empty()))
    throw std::runtime_error("--spectrum required only with cosmic source mode");
  for (double v : {cfg.thickness, cfg.sensor_width, cfg.momentum_gev, cfg.step_um, cfg.silicon_cut_um,
                   cfg.absorber_width, cfg.trigger_width, cfg.trigger_thickness,
                   cfg.trigger_threshold, cfg.trigger_window, cfg.source_width})
    if (!(v > 0.))
      throw std::runtime_error("Sizes, scales, momentum and trigger settings must be positive");
  if (cfg.absorber < 0. || cfg.theta_max_deg < 0. || cfg.theta_max_deg >= 89.)
    throw std::runtime_error("Invalid thickness/angle range");
  if (cfg.source_z >= cfg.upper_trigger_z - cfg.trigger_thickness / 2.)
    throw std::runtime_error("Source must be above upper trigger");
}
void openOutputs() {
  const fs::path output(cfg.output);
  for (const auto* file : {"steps.csv", "crossings.csv", "events.csv", "geometry_truth.csv",
                           "transport_summary.json", "RUNNING"})
    if (fs::exists(output / file))
      throw std::runtime_error("Refuse to overwrite output: " + (output / file).string());
  fs::create_directories(output);
  std::ofstream(output / "RUNNING") << "Incomplete until transport_summary.json is written.\n";
  steps.open(output / "steps.csv");
  crossings.open(output / "crossings.csv");
  events_file.open(output / "events.csv");
  if (!steps || !crossings || !events_file) throw std::runtime_error("Cannot create output files");
  steps << std::setprecision(17);
  crossings << std::setprecision(17);
  events_file << std::setprecision(17);
  steps << "event_id,plane,local_x_mm,local_y_mm,local_z_mm,edep_mev,step_length_mm,direction_x,"
           "direction_y,direction_z,track_id,parent_id,pre_local_x_mm,pre_local_y_mm,pre_local_z_mm,"
           "post_local_x_mm,post_local_y_mm,post_local_z_mm,pre_time_ns,post_time_ns,pdg_id\n";
  crossings << "event_id,plane,local_x_mm,local_y_mm,local_z_mm,world_x_mm,world_y_mm,world_z_mm,dir_"
               "x,dir_y,dir_z,kinetic_energy_gev,total_plane_edep_mev,crossing_time_ns\n";
  events_file
      << "event_id,initial_momentum_gev,source_x_mm,source_y_mm,source_z_mm,dir_x,dir_y,dir_z,upper_"
         "trigger_edep_mev,lower_trigger_edep_mev,trigger_coincidence,truth_plane_mask,deposit_plane_"
         "mask,upper_total_edep_mev,lower_total_edep_mev,trigger_window_start_ns,momentum_pdf_per_"
         "gev,angular_pdf_per_sr,position_pdf_per_mm2,primary_pdg,sampling_weight,angular_component,"
         "base_angular_pdf_per_sr,proposal_angular_pdf_per_sr,detail_saved\n";
  writeGeometry();
}
void writeSummary() {
  std::ofstream out(fs::path(cfg.output) / "transport_summary.json");
  out << std::setprecision(17);
  out << "{\n  \"geant4_version\": " << jsonString(G4Version)
      << ",\n  \"physics_list\": " << jsonString(cfg.physics) << ",\n  \"events\": " << cfg.events
      << ",\n  \"seed\": " << cfg.seed << ",\n  \"energy_deposition_steps\": " << n_steps
      << ",\n  \"primary_midplane_crossings\": " << n_cross
      << ",\n  \"trigger_events\": " << n_trigger
      << ",\n  \"trigger_full12_truth_events\": " << n_full
      << ",\n  \"events_with_silicon_deposition\": " << n_any_silicon
      << ",\n  \"active_silicon_planes\": " << 12
      << ",\n  \"silicon_thickness_mm\": " << cfg.thickness
      << ",\n  \"silicon_body_width_mm\": " << cfg.sensor_width
      << ",\n  \"readout_channels\": 384,\n  \"readout_pitch_mm\": " << cfg.pitch
      << ",\n  \"electrode_model\": \"digitization: one floating strip midway between adjacent "
         "readout centres\""
      << ",\n  \"lower_Pb_mm\": " << cfg.absorber
      << ",\n  \"lower_absorber_start_z_mm\": " << cfg.absorber_start_z
      << ",\n  \"lower_absorber_width_mm\": " << cfg.absorber_width
      << ",\n  \"silicon_max_step_um\": " << cfg.step_um
      << ",\n  \"silicon_production_range_cut_um\": " << cfg.silicon_cut_um
      << ",\n  \"source_mode\": " << jsonString(cfg.source_mode)
      << ",\n  \"source_sampler\": " << jsonString(cfg.source_sampler)
      << ",\n  \"source_geometry_conditioning\": "
      << jsonString(cfg.source_sampler == "top-trigger"
                        ? "primary ray intersects upper-trigger centre-plane square before transport"
                        : "uniform source-plane square")
      << ",\n  \"momentum_gev\": " << cfg.momentum_gev
      << ",\n  \"particle\": " << jsonString(cfg.particle)
      << ",\n  \"spectrum_file\": " << jsonString(fs::path(cfg.spectrum).filename().string())
      << ",\n  \"spectrum_measure\": \"piecewise constant differential flux per momentum; "
         "probability mass flux*(hi-lo); no transmission reweighting\""
      << ",\n  \"theta_max_deg\": " << cfg.theta_max_deg
      << ",\n  \"angular_law\": \"normal-area intensity cos^2(theta); horizontal-area density "
         "cos^3(theta) per solid angle, truncated\""
      << ",\n  \"source_z_mm\": " << cfg.source_z << ",\n  \"source_width_mm\": " << cfg.source_width
      << ",\n  \"trigger_width_mm\": " << cfg.trigger_width
      << ",\n  \"trigger_thickness_mm\": " << cfg.trigger_thickness
      << ",\n  \"upper_trigger_z_mm\": " << cfg.upper_trigger_z
      << ",\n  \"lower_trigger_z_mm\": " << cfg.lower_trigger_z
      << ",\n  \"trigger_threshold_mev\": " << cfg.trigger_threshold
      << ",\n  \"trigger_window_ns\": " << cfg.trigger_window
      << ",\n  \"trigger_model\": \"all descendants; both scintillators above threshold in common "
         "window beginning at earliest trigger deposit\""
      << ",\n  \"trigger_threshold_status\": \"adjustable simulation setting, not measured "
         "electronics calibration\""
      << ",\n  \"support_materials\": \"silicon and air only; unspecified supports omitted\""
      << ",\n  \"truth_definition\": \"primary first positive-local-w midplane crossing, "
         "interpolated within step; direction before crossing step\""
      << ",\n  \"rotation_definition\": \"active local-to-world Rz(angle)*Ry(ry)*Rx(rx), about "
         "sensor centre\""
      << ",\n  \"events_completed\": " << n_events_completed
      << ",\n  \"detail_selection\": \"all trigger-coincident events retained, including missing "
         "planes; no truth/ADC/cluster selection\""
      << ",\n  \"detailed_events_written\": " << n_detail_events
      << ",\n  \"energy_deposition_steps_written\": " << n_steps_written
      << ",\n  \"primary_midplane_crossings_written\": " << n_cross_written
      << ",\n  \"silicon_energy_deposited_total_mev\": " << total_silicon_edep
      << ",\n  \"silicon_energy_deposited_written_mev\": " << written_silicon_edep
      << ",\n  \"angular_sampling\": " << jsonString(cfg.angular_sampling)
      << ",\n  \"focus_angle_deg\": " << cfg.focus_angle_deg
      << ",\n  \"focus_probability\": " << cfg.focus_probability
      << ",\n  \"angular_component_definition\": \"0=original broad distribution, 1=focused "
         "component; both contribute inside focus cone\""
      << ",\n  \"sampling_weight_definition\": "
         "\"p_base(theta)/[a*p_focus(theta)+(1-a)*p_base(theta)]; original mode weight=1; "
         "independent momentum and source-position laws unchanged\""
      << ",\n  \"angular_pdf_column_definition\": \"base physical angular density per solid angle; "
         "actual proposal in proposal_angular_pdf_per_sr; neither includes momentum/area density\""
      << ",\n  \"weight_sum\": " << weight_sum << ",\n  \"weight_square_sum\": " << weight_square_sum
      << ",\n  \"weight_min\": " << weight_min << ",\n  \"weight_max\": " << weight_max
      << ",\n  \"trigger_weight_sum\": " << trigger_weight_sum
      << ",\n  \"trigger_full12_truth_weight_sum\": " << full_weight_sum
      << ",\n  \"no_position_smearing\": true,\n  \"truth_used_for_selection\": false\n}\n";
  out.close();
  if (!out) throw std::runtime_error("Failed writing completion summary");
  fs::remove(fs::path(cfg.output) / "RUNNING");
}
int main(int argc, char** argv) {
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
        help();
        return 0;
      }
    parse(argc, argv);
    loadGeometry();
    G4PhysListFactory factory;
    if (!factory.IsReferencePhysList(cfg.physics))
      throw std::runtime_error("Unknown physics list: " + cfg.physics);
    CLHEP::HepRandom::setTheSeed(cfg.seed);
    auto* run = new G4RunManager;
    run->SetUserInitialization(new Detector);
    auto* physics = factory.GetReferencePhysList(cfg.physics);
    physics->SetVerboseLevel(0);
    auto* limiter = new G4StepLimiterPhysics();
    limiter->SetApplyToAll(true);
    physics->RegisterPhysics(limiter);
    run->SetUserInitialization(physics);
    run->SetUserAction(new Primary);
    run->SetUserAction(new Stepping);
    run->SetUserAction(new Events);
    openOutputs();
    G4UImanager::GetUIpointer()->ApplyCommand("/run/verbose 0");
    G4UImanager::GetUIpointer()->ApplyCommand("/event/verbose 0");
    run->Initialize();
    run->BeamOn(cfg.events);
    if (n_events_completed != cfg.events) throw std::runtime_error("Incomplete transport run");
    steps.flush();
    crossings.flush();
    events_file.flush();
    if (!steps || !crossings || !events_file)
      throw std::runtime_error("Transport output failed (disk/quota?)");
    steps.close();
    crossings.close();
    events_file.close();
    writeSummary();
    delete run;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << std::endl;
    return 1;
  }
}
