#include "ReplayManifest.h"
#include "Tools/Math/CameraRotation.h"
#include <cctype>
#include <charconv>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace
{
  bool sameFile(const fs::path& a, const fs::path& b)
  {
    if(fs::exists(a))
      return fs::exists(b) && fs::equivalent(a, b);
    return fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b));
  }

  template<typename T> T decimal(std::istringstream& input)
  {
    std::string word;
    input >> word;
    T result{};
    const auto end = word.data() + word.size();
    const auto parsed = std::from_chars(word.data(), end, result);
    if(parsed.ec != std::errc() || parsed.ptr != end)
      throw std::runtime_error("expected unsigned decimal timestamp");
    return result;
  }

  template<typename T = float> T number(std::istringstream& input)
  {
    T value;
    if(!(input >> value) || !std::isfinite(value))
      throw std::runtime_error("expected finite calibration or odometry");
    if(!input.eof() && !std::isspace(input.peek()))
      throw std::runtime_error("missing manifest field separator");
    return value;
  }
}

ReplayManifest::ReplayManifest(const Path& manifest, const std::vector<Path>& destinations,
                               bool live, bool modeling, bool simulated) :
  live(live), modeling(modeling), simulated(simulated), path(manifest), outputs(destinations)
{
  protect(path);
}

void ReplayManifest::protect(const Path& input) const
{
  for(const auto& output : outputs)
    if(sameFile(input, output))
      throw std::runtime_error("replay output aliases input: " + input.string());
}

void ReplayManifest::initializeOutputs() const
{
  // A live producer can create the manifest while we wait for its first row.
  protect(path);
  // Opening in append mode first also catches case aliases of new files on
  // case-insensitive volumes. Do not replace the live reader's open inode.
  for(size_t i = 0; i < outputs.size(); ++i)
  {
    const Path& file = outputs[i];
    if(file.empty() || (fs::exists(file) ? !fs::is_regular_file(file) || (live && fs::file_size(file) != 0)
                                        : fs::is_symlink(file)))
      throw std::runtime_error("invalid output or nonempty live output: " + file.string());
    if(!std::ofstream(file, std::ios::app))
      throw std::runtime_error("cannot open output: " + file.string());
    for(size_t j = 0; j < i; ++j)
      if(fs::equivalent(file, outputs[j]))
        throw std::runtime_error("replay outputs alias: " + file.string());
  }
  if(!live)
    for(const auto& file : outputs)
      if(!std::ofstream(file, std::ios::trunc))
        throw std::runtime_error("cannot initialize output: " + file.string());
}

void ReplayManifest::append(const std::string& row)
{
  std::istringstream fields(row);
  Frame frame;
  frame.timestamp = decimal<unsigned>(fields);
  if(frame.timestamp <= lastTimestamp)
    throw std::runtime_error("timestamps must be positive and strictly increasing");
  frame.widthPairs = number<int>(fields);
  frame.height = number<int>(fields);
  if(!((frame.widthPairs == 272 && frame.height == 448) || (frame.widthPairs == 320 && frame.height == 480)))
    throw std::runtime_error("expected 544x448 or 640x480 YUYV");
  if(widthPairs && (frame.widthPairs != widthPairs || frame.height != height))
    throw std::runtime_error("camera resolution changed during replay");

  frame.fx = number(fields);
  frame.fy = number(fields);
  frame.cx = number(fields);
  frame.cy = number(fields);
  for(float& value : frame.rotation)
    value = number(fields);
  if(!CameraRotation::isValid(frame.rotation))
    throw std::runtime_error("expected a proper camera rotation");
  for(float& value : frame.translation)
    value = number(fields);
  frame.ballRadius = number(fields);
  std::string name;
  if(!(frame.fx > 0.f && frame.fy > 0.f && frame.ballRadius > 0.f) || !(fields >> name) ||
     name.find('\0') != std::string::npos)
    throw std::runtime_error("expected positive focal lengths, ball radius and an image path");
  fields >> std::ws;
  if(modeling || !fields.eof())
  {
    for(float& value : frame.odometry)
      value = number(fields);
    frame.bodyYawRate = number(fields);
    fields >> std::ws;
    if(!fields.eof())
    {
      // On-robot manifests can append the host receive time in nanoseconds.
      decimal<unsigned long long>(fields);
      fields >> std::ws;
      if(!fields.eof())
        throw std::runtime_error("unexpected trailing manifest fields");
    }
  }

  frame.image = path.parent_path() / name;
  protect(frame.image);
  if(!fs::is_regular_file(frame.image) || fs::file_size(frame.image) != static_cast<size_t>(frame.widthPairs) * frame.height * 4)
    throw std::runtime_error("missing or mis-sized YUYV image: " + frame.image.string());
  widthPairs = frame.widthPairs;
  height = frame.height;
  lastTimestamp = frame.timestamp;
  frames.push_back(std::move(frame));
  ++loaded;
}

void ReplayManifest::scan()
{
  const bool final = !live || stopping;
  if(!stream.is_open())
  {
    if(!final && !fs::exists(path))
      return;
    if(!fs::is_regular_file(path))
      throw std::runtime_error("expected regular replay manifest: " + path.string());
    stream.open(path, std::ios::binary);
  }
  stream.clear();
  stream.seekg(offset);
  const auto length = fs::file_size(path);
  if(!stream || length < static_cast<std::uintmax_t>(offset) || (drainLimit && length < *drainLimit))
    throw std::runtime_error("unreadable or truncated manifest: " + path.string());
  // Freeze the drain boundary once. A producer still appending after stop
  // cannot hold the reader open indefinitely.
  if(live && final && !drainLimit)
    drainLimit = length;
  std::string row;
  while((!drainLimit || static_cast<std::uintmax_t>(offset) < *drainLimit) && std::getline(stream, row))
  {
    const auto next = offset + static_cast<std::streamoff>(row.size()) + 1;
    if(live && (stream.eof() || (drainLimit && static_cast<std::uintmax_t>(next) > *drainLimit)))
    {
      if(final)
        throw std::runtime_error("incomplete final live manifest row");
      break; // Retry the partial row at its original byte offset.
    }
    offset = next;
    if(row.empty() || row.front() == '#')
      continue;
    try
    {
      append(row);
    }
    catch(const std::exception& error)
    {
      throw std::runtime_error(path.string() + ": frame " + std::to_string(loaded.load()) + ": " + error.what());
    }
    // A live producer can continue appending while we read. Deliver each
    // committed row before inspecting the next (possibly incomplete) one.
    if(live)
      return;
  }
  if(stream.bad() || (stream.fail() && !stream.eof()))
    throw std::runtime_error("failed reading manifest: " + path.string());
  if(final)
  {
    if(!loaded)
      throw std::runtime_error("empty replay manifest: " + path.string());
    sealed = true;
  }
}

bool ReplayManifest::prepareFrame()
{
  if(ready)
    return true;
  if(frames.empty() && !sealed)
    scan();
  if(frames.empty())
    return false;

  // Validate the actual read before allowing any downstream module to run.
  const Frame& frame = current();
  buffer.resize(static_cast<size_t>(widthPairs) * height * 4);
  std::ifstream image(frame.image, std::ios::binary);
  if(!image.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size())) ||
     image.peek() != std::char_traits<char>::eof() || image.bad())
    throw std::runtime_error("failed reading exact YUYV payload: " + frame.image.string());
  ready = true;
  return true;
}

void ReplayManifest::advance()
{
  ready = false;
  frames.pop_front();
  ++completed;
}
