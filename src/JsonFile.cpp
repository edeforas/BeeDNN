/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include <sstream>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <stdexcept>
using namespace std;

#include "JsonFile.h"

//////////////////////////////////////////////////////////////////////////////
JsonFileWriter::JsonFileWriter()
{ 
    clear();
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::clear()
{
    _sSectionIndent = "    ";
    _sOut = "";
    _bPendingComma = false;
}
//////////////////////////////////////////////////////////////////////////////
string JsonFileWriter::to_string()
{
    return "{"+_sOut+"\n}";
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::enter_section(const string& sSection)
{
    if (_bPendingComma)
        _sOut += ",";

    _sOut += "\n" + _sSectionIndent + "\"" + sSection + "\":{";

    _sSectionIndent += "    ";
	_bPendingComma=false;
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::leave_section()
{
    _sSectionIndent = _sSectionIndent.substr(4);

    _sOut += "\n" + _sSectionIndent + "}";
	_bPendingComma=true;
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add(const string& sKey,const string& sVal)
{
    add_string(sKey, "\"" + sVal + "\"");
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add(const string& sKey, int iVal)
{
    stringstream ss;
    ss << iVal;
    add_string(sKey, ss.str());
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add(const string& sKey, float fVal)
{
    stringstream ss;
    ss << fVal;
    add_string(sKey, ss.str());
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add(const string& sKey, bool bVal)
{
    add_string(sKey, (bVal ? "true" : "false"));
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add_array(const string& sKey, int iSize, const float* pVal)
{
    stringstream ss;
    for (int i = 0; i < iSize; i++)
    {
        ss << pVal[i];
        if (i != iSize - 1)
            ss << ",";
    }

    add_string(sKey, "[" + ss.str() +"]");
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::add_string(const string& sKey,const string& s)
{
    if (_bPendingComma)
        _sOut += ",";
	
    _sOut += "\n" + _sSectionIndent + "\"" + sKey + "\":" + s;
	_bPendingComma=true;
}
//////////////////////////////////////////////////////////////////////////////
void JsonFileWriter::save(const string& sFile)
{
    std::ofstream f(sFile);
    f << this->to_string();
}

JsonValue::JsonValue() : _type(Type::Null) {}
JsonValue::JsonValue(const std::string& value) : _type(Type::String), _scalar(value) {}
JsonValue::Type JsonValue::type() const { return _type; }

bool JsonValue::has(const std::string& key) const
{
    return _type == Type::Object && _object.find(key) != _object.end();
}

const JsonValue& JsonValue::get(const std::string& key) const
{
    static JsonValue nullValue;
    if (_type != Type::Object)
        return nullValue;
    auto it = _object.find(key);
    return it == _object.end() ? nullValue : it->second;
}

const JsonValue& JsonValue::get(size_t index) const
{
    static JsonValue nullValue;
    return index < _array.size() ? _array[index] : nullValue;
}

size_t JsonValue::size() const
{
    return _type == Type::Array ? _array.size() : (_type == Type::Object ? _object.size() : 0);
}

std::string JsonValue::string_value() const { return _scalar; }
int JsonValue::int_value() const { return _scalar.empty() ? 0 : std::atoi(_scalar.c_str()); }
float JsonValue::float_value() const { return _scalar.empty() ? 0.f : (float)std::atof(_scalar.c_str()); }
bool JsonValue::bool_value() const { return _scalar == "true"; }

std::vector<float> JsonValue::float_array() const
{
    std::vector<float> result;
    if (_type == Type::Array)
        for (const JsonValue& value : _array)
            result.push_back(value.float_value());
    return result;
}

void JsonValue::set_object() { _type = Type::Object; _object.clear(); _array.clear(); _scalar.clear(); }
void JsonValue::set_array() { _type = Type::Array; _object.clear(); _array.clear(); _scalar.clear(); }
void JsonValue::set_string(const std::string& value) { _type = Type::String; _scalar = value; }
void JsonValue::set_number(const std::string& value) { _type = Type::Number; _scalar = value; }
void JsonValue::set_bool(bool value) { _type = Type::Bool; _scalar = value ? "true" : "false"; }
void JsonValue::add(const std::string& key, const JsonValue& value) { _object[key] = value; }
void JsonValue::add(const JsonValue& value) { _array.push_back(value); }

namespace
{
class JsonParser
{
public:
    explicit JsonParser(const std::string& s) : _s(s), _p(0) {}

    bool parse(JsonValue& root)
    {
        skip();
        if (!parse_value(root))
            return false;
        skip();
        return _p == _s.size();
    }

private:
    void skip()
    {
        while (_p < _s.size() && std::isspace((unsigned char)_s[_p]))
            ++_p;
    }

    bool consume(char c)
    {
        skip();
        if (_p >= _s.size() || _s[_p] != c)
            return false;
        ++_p;
        return true;
    }

    bool parse_value(JsonValue& value)
    {
        skip();
        if (_p >= _s.size())
            return false;

        if (_s[_p] == '{')
            return parse_object(value);
        if (_s[_p] == '[')
            return parse_array(value);
        if (_s[_p] == '"')
            return parse_string(value);
        if (_s.compare(_p, 4, "true") == 0)
        {
            _p += 4;
            value.set_bool(true);
            return true;
        }
        if (_s.compare(_p, 5, "false") == 0)
        {
            _p += 5;
            value.set_bool(false);
            return true;
        }
        if (_s.compare(_p, 4, "null") == 0)
        {
            _p += 4;
            return true;
        }

        size_t start = _p;
        if (_s[_p] == '-' || _s[_p] == '+')
            ++_p;
        while (_p < _s.size() && (std::isdigit((unsigned char)_s[_p]) || _s[_p] == '.' ||
               _s[_p] == 'e' || _s[_p] == 'E' || _s[_p] == '+' || _s[_p] == '-'))
            ++_p;
        if (start == _p)
            return false;
        value.set_number(_s.substr(start, _p - start));
        return true;
    }

    bool parse_object(JsonValue& value)
    {
        value.set_object();
        if (!consume('{'))
            return false;
        skip();
        if (consume('}'))
            return true;

        for (;;)
        {
            JsonValue key;
            if (!parse_string(key))
                return false;
            if (!consume(':'))
                return false;
            JsonValue member;
            if (!parse_value(member))
                return false;
            value.add(key.string_value(), member);
            skip();
            if (consume('}'))
                return true;
            if (!consume(','))
                return false;
        }
    }

    bool parse_array(JsonValue& value)
    {
        value.set_array();
        if (!consume('['))
            return false;
        skip();
        if (consume(']'))
            return true;

        for (;;)
        {
            JsonValue member;
            if (!parse_value(member))
                return false;
            value.add(member);
            skip();
            if (consume(']'))
                return true;
            if (!consume(','))
                return false;
        }
    }

    bool parse_string(JsonValue& value)
    {
        if (!consume('"'))
            return false;
        std::string out;
        while (_p < _s.size())
        {
            char c = _s[_p++];
            if (c == '"')
            {
                value.set_string(out);
                return true;
            }
            if (c == '\\')
            {
                if (_p >= _s.size())
                    return false;
                char escaped = _s[_p++];
                switch (escaped)
                {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                default: return false;
                }
            }
            else
                out += c;
        }
        return false;
    }

    const std::string& _s;
    size_t _p;
};
}

JsonFileReader::JsonFileReader() : _loaded(false) {}
bool JsonFileReader::load(const std::string& sFile)
{
    std::ifstream f(sFile);
    if (!f)
    {
        _loaded = false;
        return false;
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    _loaded = parse(s);
    return _loaded;
}

bool JsonFileReader::loaded() const { return _loaded; }
const JsonValue& JsonFileReader::root() const { return _root; }
bool JsonFileReader::parse(const std::string& s)
{
    JsonParser parser(s);
    return parser.parse(_root);
}
//////////////////////////////////////////////////////////////////////////////


/*string JsonFile::find_key(string s, string sKey)
{
    auto i = s.find(sKey + ":");

    if (i == string::npos)
        return "";

    i += sKey.size() + 1;

    auto i2 = s.find("\n", i);

    if (i2 == string::npos)
        i2 = s.size();

    string s2 = s.substr(i, i2 - i);

    //trim right
    auto i3 = s2.find_last_not_of(" \t\r\n");
    if (i3 != string::npos)
        return s2.substr(0, i3 + 1);
    else
        return s2;
}
//////////////////////////////////////////////////////////////////////////////
void JsonFile::split(string s, vector<string>& vsItems, char cDelimiter)
{
    vsItems.clear();

    istringstream f(s);
    string sitem;
    while (getline(f, sitem, cDelimiter))
        vsItems.push_back(sitem);
}
//////////////////////////////////////////////////////////////////////////////
*/